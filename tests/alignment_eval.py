#!/usr/bin/env python3
"""Check the chord-based alignment for re-recorded karaoke on synthetic songs with known timing.

Each case renders the same song structure twice: an "original" (one band sound plus a sung
melody) and a "karaoke re-recording" (another band sound, its own drum feel, maybe another
tempo, key, or intro length). The true original->karaoke time map is known, so we can measure
how far the alignment is off, in milliseconds and in beats.

  python tests/alignment_eval.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'tools'))
import make_song_pack as msp  # noqa: E402

SR = msp.SR
CHORDS = {'I': [0, 4, 7], 'V': [7, 11, 14], 'vi': [9, 12, 16], 'IV': [5, 9, 12], 'ii': [2, 5, 9], 'iii': [4, 7, 11]}
VERSE = ['I', 'V', 'vi', 'IV'] * 2
CHORUS = ['IV', 'I', 'V', 'vi', 'IV', 'I', 'ii', 'V']
BRIDGE = ['vi', 'iii', 'IV', 'I', 'ii', 'iii', 'IV', 'V']
SONG = ['I', 'IV'] * 2 + VERSE + CHORUS + VERSE + CHORUS + BRIDGE + CHORUS + CHORUS


def hz(m):
    return 440 * 2 ** ((m - 69) / 12)


def render(beat, root=48, timbre=1.0, seed=0, vocal=True, swing=0.0):
    r = np.random.default_rng(seed)
    bar = 4 * beat
    n = int((len(SONG) * bar + 2) * SR)
    out = np.zeros(n)
    mel = np.random.default_rng(42)  # same melody in every rendering
    for b, name in enumerate(SONG):
        ch = [root + x for x in CHORDS[name]]
        n0 = int(b * bar * SR); n1 = int((b + 1) * bar * SR)
        tt = np.arange(n1 - n0) / SR
        pad = sum(sum(np.sin(2 * np.pi * hz(m + 12) * k * tt + k * timbre) / k ** (1.2 + 0.3 * timbre) for k in range(1, 6)) for m in ch)
        out[n0:n1] += 0.08 * pad * np.minimum(1, tt / 0.1)
        for q in range(4):
            q0 = n0 + int((q * beat + (swing * beat if q % 2 else 0)) * SR)
            bt = np.arange(int(beat * SR)) / SR
            seg = 0.3 * np.exp(-bt * 5) * np.sin(2 * np.pi * hz(ch[0] - 12) * bt)
            seg += (q % 2 == 0) * 0.5 * np.exp(-bt * 30) * np.sin(2 * np.pi * (50 + 80 * np.exp(-bt * 40)) * bt)
            seg += (q % 2 == 1) * 0.3 * np.exp(-bt * 25) * r.standard_normal(len(bt))
            seg += 0.05 * np.exp(-bt * 60) * r.standard_normal(len(bt))
            out[q0:q0 + len(bt)] += seg[: max(0, min(len(bt), n - q0))]
        if vocal and b >= 4:
            for q in range(4):
                m = ch[mel.integers(3)] + 12
                q0 = n0 + int(q * beat * SR)
                bt = np.arange(int(beat * SR)) / SR
                out[q0:q0 + len(bt)] += 0.25 * np.minimum(1, bt / 0.03) * sum(np.sin(2 * np.pi * hz(m) * k * bt) / k for k in (1, 2, 3))
    return out


def run_case(name, orig_beat, kara_beat, kara_root=48, intro=0.0, orig_lead=0.0, cut=None):
    orig = np.concatenate([np.zeros(int(orig_lead * SR)), render(orig_beat, timbre=1.0, seed=1)])
    kara = render(kara_beat, root=kara_root, timbre=1.35, seed=7, vocal=False, swing=0.04)
    if cut:  # karaoke edit: bars [c0, c0 + cn) removed
        c0, cn = cut
        bk = 4 * kara_beat
        kara = np.concatenate([kara[: int(c0 * bk * SR)], kara[int((c0 + cn) * bk * SR):]])
    kara = np.concatenate([np.zeros(int(intro * SR)), kara])
    kara += 0.01 * np.random.default_rng(5).standard_normal(len(kara))
    to, tk, info = msp.chroma_align(orig, kara)
    # truth: song time s (seconds of the original after its lead-in) -> karaoke time
    s = to - orig_lead
    valid = (s > 0) & (s < len(SONG) * 4 * orig_beat)
    truth = intro + s * (kara_beat / orig_beat)
    if cut:
        c0, cn = cut
        bo = 4 * orig_beat
        gone = (s >= c0 * bo) & (s < (c0 + cn) * bo)
        truth = np.where(s >= (c0 + cn) * bo, truth - cn * 4 * kara_beat, truth)
        valid &= ~gone
        # allow a couple of seconds around the splice for the path to switch over
        valid &= np.abs(s - c0 * bo) > 3
    err = np.abs(tk - truth)[valid]
    print(f'{name:46} key {info["keyShift"]:+d}  offset {info["offsetSec"]:7.3f}s  '
          f'median err {1000 * np.median(err):5.0f} ms  max {1000 * err.max():5.0f} ms  '
          f'({err.max() / kara_beat:.2f} beat)  chord match {info["chordMatch"]}')
    return err.max() / kara_beat


def main():
    worst = []
    worst.append(run_case('same tempo, 3.2 s longer karaoke intro', 0.5, 0.5, intro=3.2))
    worst.append(run_case('karaoke 1.5% faster', 0.5, 0.5 / 1.015, intro=1.0))
    worst.append(run_case('karaoke 2% slower + original has 7 s lead-in', 0.5, 0.5 * 1.02, orig_lead=7.0))
    worst.append(run_case('karaoke 2 semitones up', 0.5, 0.5, kara_root=50, intro=2.0))
    worst.append(run_case('karaoke a fifth down (key vs fifth confusion)', 0.5, 0.5, kara_root=41, intro=0.4))
    worst.append(run_case('fast song (150 BPM), karaoke 1% faster', 0.4, 0.4 / 1.01, intro=4.0))
    worst.append(run_case('karaoke drops a chorus (8 bars cut)', 0.5, 0.5, intro=1.5, cut=(44, 8)))
    ok = max(worst) < 0.25
    print('PASS' if ok else 'FAIL', f'(worst {max(worst):.2f} beat, need < 0.25)')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
