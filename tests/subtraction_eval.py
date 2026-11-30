#!/usr/bin/env python3
"""Stress-test the karaoke-subtraction idea on synthetic songs where the true vocal is known.

Each case builds an "original" (vocal + band) and a "karaoke version" that differs the way
real uploads do, runs both through lossy Opus (like YouTube audio), then runs
tools/make_song_pack.py and compares the extracted contour with the true vocal's contour.

  python tests/subtraction_eval.py
"""
import json
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from scipy.signal import fftconvolve, lfilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'tools'))
import make_song_pack as msp  # noqa: E402

SR = 44100
BEAT = 0.5
rng = np.random.default_rng(3)


def hz(m):
    return 440 * 2 ** ((m - 69) / 12)


def melody(n_bars=28):
    notes, scale = [], [0, 2, 4, 5, 7, 9, 11, 12, 14]
    for bar in range(n_bars):
        if bar % 4 == 0:
            notes.append((None, 2.0))
            beats = 2.0
        else:
            beats = 0.0
        while beats < 4:
            d = rng.choice([0.5, 1, 1, 1.5, 2])
            d = min(d, 4 - beats)
            notes.append((60 + int(rng.choice(scale)), d))
            beats += d
    return notes


def vocal_track(notes, start=4 * BEAT):
    total = start + sum(d for _, d in notes) * BEAT + 2
    out = np.zeros(int(total * SR))
    t, ph = start, 0.0
    for m, d in notes:
        n0, n1 = int(t * SR), int((t + d * BEAT) * SR)
        if m is not None:
            tt = np.arange(n1 - n0) / SR
            f = hz(m) * (1 + 0.006 * np.sin(2 * np.pi * 5.3 * tt) * np.minimum(1, tt / 0.25))
            phase = ph + np.cumsum(2 * np.pi * f / SR)
            ph = phase[-1]
            env = np.minimum(1, np.minimum(tt / 0.05, (tt[-1] - tt) / 0.06 + 1e-3))
            # crude formants: emphasize harmonics 2-4
            v = sum(a * np.sin(k * phase) for k, a in [(1, .5), (2, .8), (3, .6), (4, .35), (5, .15), (6, .08)])
            breath = 0.02 * rng.standard_normal(len(tt))
            out[n0:n1] += env * (v / 2.5 + breath)
        t += d * BEAT
    return out


def band_track(n, chords_seed=0, timbre=1.0, noise_seed=None):
    r = np.random.default_rng(chords_seed)
    rn = np.random.default_rng(chords_seed if noise_seed is None else noise_seed)
    t = np.arange(n) / SR
    prog = [[48, 52, 55], [45, 48, 52], [41, 45, 48], [43, 47, 50]]
    left, right = np.zeros(n), np.zeros(n)
    bar = 4 * BEAT
    for i in range(int(n / SR / bar) + 1):
        ch = prog[r.integers(4)]  # chords vary bar to bar so the song doesn't repeat exactly
        n0, n1 = int(i * bar * SR), min(n, int((i + 1) * bar * SR))
        if n0 >= n:
            break
        tt = t[n0:n1] - t[n0]
        pad = sum(sum(np.sin(2 * np.pi * hz(m + 12) * k * timbre * tt) / k ** 1.3 for k in range(1, 6)) for m in ch)
        env = np.minimum(1, tt / 0.15) * (1 - 0.4 * tt / bar)
        left[n0:n1] += 0.10 * pad * env
        right[n0:n1] += 0.07 * pad * env
        for b in range(4):  # bass + drums
            b0 = n0 + int(b * BEAT * SR)
            if b0 >= n1:
                break
            bt = np.arange(min(int(BEAT * SR), n1 - b0)) / SR
            bass = 0.35 * np.exp(-bt * 4) * np.sin(2 * np.pi * hz(ch[0] - 12) * bt)
            kick = (b % 2 == 0 or r.random() < 0.3) * 0.5 * np.exp(-bt * 30) * np.sin(2 * np.pi * (50 + 80 * np.exp(-bt * 40)) * bt)
            hat = r.uniform(0, 0.1) * np.exp(-bt * 60) * rn.standard_normal(len(bt))
            left[b0:b0 + len(bt)] += bass + kick + hat * 0.6
            right[b0:b0 + len(bt)] += bass + kick + hat
    return np.stack([left, right], 1)


_IR = np.random.default_rng(11).standard_normal((int(1.2 * SR), 2)) * np.exp(-np.arange(int(1.2 * SR)) / SR * 5)[:, None]
_IR /= np.sqrt((_IR ** 2).sum(0))


def reverb(x, mix=0.25):
    """Same stereo room every time, like a fixed studio mix."""
    if x.ndim == 1:
        return x + mix * fftconvolve(x, _IR[:, 0])[: len(x)]
    wet = fftconvolve(x, _IR, axes=0)[: len(x)]
    return x + mix * wet


def opus(x, path):
    """Round-trip through 128 kbps Opus like YouTube audio."""
    x = x / (np.abs(x).max() + 1e-9) * 0.9
    raw = x.astype(np.float32).tobytes()
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '2', '-i', '-',
                    '-c:a', 'libopus', '-b:a', '128k', path], input=raw, check=True)


def contour_of(x_mono):
    return msp.contour(np.interp(np.arange(int(len(x_mono) * msp.SR / SR)) * SR / msp.SR,
                                 np.arange(len(x_mono)), x_mono))


def compare(truth, got):
    a = np.array([np.nan if v is None else v for v in truth['midi']])
    b = np.array([np.nan if v is None else v for v in got['midi']])
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    tv, gv = ~np.isnan(a), ~np.isnan(b)
    both = tv & gv
    d = np.abs(a[both] - b[both])
    d = np.minimum(d % 12, 12 - d % 12)  # octave errors count as right (scoring forgives them too)
    acc = (d < 0.5).sum() / max(1, tv.sum())
    false_voiced = (gv & ~tv).sum() / max(1, (~tv).sum())
    return acc, false_voiced


def main():
    notes = melody()
    vocal = vocal_track(notes)
    n = len(vocal)
    band = band_track(n)
    pan = np.stack([vocal, vocal], 1)
    original = reverb(band + 0.8 * pan)
    truth = contour_of(reverb(vocal))  # the reverb tail is part of the real vocal take

    def shift_samples(x, sec):
        k = int(sec * SR)
        return np.concatenate([np.zeros((k, 2)), x]) if k > 0 else x[-k:]

    def eq(x):  # different master: brighter, louder, softly limited
        b = [1.25, -0.25]
        y = np.stack([lfilter(b, [1], x[:, c]) for c in range(2)], 1) * 1.6
        return np.tanh(y) / 1.2

    def speed(x, ratio):
        idx = np.arange(0, len(x) - 1, ratio)
        return np.stack([np.interp(idx, np.arange(len(x)), x[:, c]) for c in range(2)], 1)

    cases = {
        'official instrumental (same master, 2.4s offset)': shift_samples(reverb(band) * 0.8, 2.4),
        'remastered instrumental (EQ + limiting)': shift_samples(eq(reverb(band)), 1.1),
        'instrumental 0.3% faster (pitch-preserving edit)': shift_samples(speed(reverb(band), 1.003), 0.7),
        'karaoke channel re-recording (same song, new players)': shift_samples(speed(reverb(band_track(n, timbre=1.004, noise_seed=9)), 1.002), 1.5),
        'karaoke in a different key (+2 semitones)': shift_samples(speed(reverb(band), 2 ** (2 / 12)), 0.5),
    }

    with tempfile.TemporaryDirectory() as tmp:
        orig_path = os.path.join(tmp, 'original.opus')
        opus(original, orig_path)
        print(f'{"case":52} {"leak dB":>8} {"verdict":>9} {"pitch acc":>9} {"false voiced":>12}')
        for name, kara in cases.items():
            kp = os.path.join(tmp, 'karaoke.opus')
            opus(kara, kp)
            args = SimpleNamespace(original=orig_path, karaoke=kp, play='karaoke', method='subtract',
                                   title=name, out=os.path.join(tmp, 'pack.json'), cache=os.path.join(tmp, 'c'))
            import contextlib, io
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                pack = msp.build(args)
            acc, fv = compare(truth, pack)
            d = pack['diagnostics']
            print(f'{name:52} {d["leakDb"]:8.1f} {d["subtraction"]:>9} {acc:9.0%} {fv:12.0%}'
                  f'   offset {d["offsetSec"]}s key {d["keyShift"]:+d}')
        # Upper bound: the clean vocal itself
        acc, fv = compare(truth, contour_of(original.mean(1)))
        print(f'{"(no separation: pitch-track the full mix)":52} {"":8} {"":>9} {acc:9.0%} {fv:12.0%}')


if __name__ == '__main__':
    main()
