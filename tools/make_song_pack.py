#!/usr/bin/env python3
"""Build a Kan-aroke song pack: a reference vocal pitch contour lined up to a YouTube video.

The browser can't read audio from a YouTube embed, so this runs once per song, offline:

  1. Download the original song and its karaoke/instrumental version (yt-dlp), or use local files.
  2. Line them up. Same-master instrumentals: onset fingerprints + waveform cross-correlation.
     Re-recorded karaoke: DTW over chord (chroma) sequences, any key, then a beat-level nudge
     from onset envelopes; the vocal contour is mapped onto the karaoke's own timing.
  3. Subtract the instrumental from the original in the frequency domain. A per-frequency complex
     gain is fitted every few seconds, which absorbs volume, EQ and small phase differences
     between the two masters. What's left is the vocal.
  4. Judge whether the cancellation actually worked. If not, fall back to Demucs (an ML vocal
     separator) on the original, when it's installed.
  5. Pitch-track the vocal with the app's own tracker (tools/contour.mjs) and write songs/<slug>.json.

Usage:
  python tools/make_song_pack.py --title "Song - Artist" \
      --original https://youtu.be/ORIGINAL --karaoke https://youtu.be/KARAOKE --play karaoke

Requires: ffmpeg, node, `pip install numpy scipy yt-dlp` (and optionally `pip install demucs`).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from scipy.signal import stft, istft

SR = 22050
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


# ---------------------------------------------------------------- loading
def youtube_id(src):
    m = re.search(r'(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})', src)
    return m.group(1) if m else None


def fetch(src, cache):
    """Return a local audio path for a file path or a YouTube URL."""
    if os.path.exists(src):
        return src
    import yt_dlp  # only needed for URLs
    os.makedirs(cache, exist_ok=True)
    opts = {'format': 'bestaudio/best', 'outtmpl': os.path.join(cache, '%(id)s.%(ext)s'),
            'quiet': True, 'noplaylist': True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(src, download=True)
        return ydl.prepare_filename(info)


def load(path):
    """Decode any audio/video file to float32 stereo at SR."""
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-ac', '2', '-ar', str(SR), '-f', 'f32le', '-'],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).astype(np.float64)


# ---------------------------------------------------------------- alignment
ENV_HOP = 256  # 11.6 ms


def onset_env(mono):
    _, _, Z = stft(mono, SR, nperseg=1024, noverlap=1024 - ENV_HOP, boundary=None, padded=False)
    L = np.log1p(100 * np.abs(Z))
    flux = np.maximum(0, np.diff(L, axis=1)).sum(0)
    k = 50
    flux = flux - np.convolve(flux, np.ones(k) / k, mode='same')
    return flux / (flux.std() + 1e-9)


def band_envs(mono, bands=24):
    """Log energy in log-spaced bands, each high-passed and normalized: a timbre+rhythm fingerprint."""
    f, _, Z = stft(mono, SR, nperseg=1024, noverlap=1024 - ENV_HOP, boundary=None, padded=False)
    P = np.abs(Z) ** 2
    edges = np.geomspace(60, 8000, bands + 1)
    E = np.stack([P[(f >= lo) & (f < hi)].sum(0) for lo, hi in zip(edges[:-1], edges[1:])])
    E = np.log(E + 1e-8)
    k = 40
    E = E - np.apply_along_axis(lambda r: np.convolve(r, np.ones(k) / k, mode='same'), 1, E)
    return E / (E.std(1, keepdims=True) + 1e-9)


def multi_best_lag(K, A):
    """best_lag summed over bands (rows)."""
    total = None
    for kr, ar in zip(K, A):
        lags, c = xcorr(kr, ar)
        total = c if total is None else total + c
    i = int(np.argmax(total))
    return int(lags[i]), float(total[i])


def xcorr(a, b):
    """c[lag] = sum_n a[n + lag] * b[n], for lags in [-(len(b)-1), len(a)-1]; returns (lags, c)."""
    n = len(a) + len(b) - 1
    size = 1 << (n - 1).bit_length()
    c = np.fft.irfft(np.fft.rfft(a, size) * np.conj(np.fft.rfft(b, size)), size)
    c = np.concatenate([c[-(len(b) - 1):], c[:len(a)]]) if len(b) > 1 else c[:len(a)]
    return np.arange(-(len(b) - 1), len(a)), c


def best_lag(a, b, center=0, radius=None):
    lags, c = xcorr(a, b)
    if radius is not None:
        keep = np.abs(lags - center) <= radius
        lags, c = lags[keep], c[keep]
    i = int(np.argmax(c))
    return int(lags[i]), float(c[i])


def refine(orig_mono, kara_mono, start, lag, win=3 * SR, radius=int(0.03 * SR)):
    """Sample-accurate lag near `lag` for the original window starting at `start`, with a 0-1 match score."""
    seg = orig_mono[start:start + win]
    lo = start + lag - radius - 1
    hi = start + lag + win + radius + 1
    if len(seg) < win or lo < 0 or hi > len(kara_mono) or not seg.any():
        return None, 0.0
    ref = kara_mono[lo:hi]
    fine, peak = best_lag(ref, seg, center=start + lag - lo, radius=radius)
    other = ref[fine:fine + win]
    return fine + lo - start, peak / (np.linalg.norm(seg) * np.linalg.norm(other) + 1e-9)


def align(orig_mono, kara_mono, hint=None):
    """Find where original t=0 sits in the karaoke track, plus a per-chunk offset curve.

    Returns (global lag in samples, rows of (time in original, lag, match 0-1)).
    """
    blur = np.exp(-0.5 * (np.arange(-8, 9) / 3) ** 2)  # ~35 ms, tolerates slight tempo drift
    eo = np.convolve(onset_env(orig_mono), blur, mode='same')
    ek = np.convolve(onset_env(kara_mono), blur, mode='same')
    # Each 15 s piece of the original searches the whole karaoke track on its own, so a small
    # tempo difference can't smear the match and a repeated chorus can't win by itself.
    chunk = int(15 * SR / ENV_HOP)
    Bo, Bk = band_envs(orig_mono), band_envs(kara_mono)
    votes = []
    for c0 in range(0, Bo.shape[1] - chunk + 1, chunk // 2):
        A = Bo[:, c0:c0 + chunk]
        lag, peak = multi_best_lag(Bk, A)
        votes.append((lag - c0, peak / ((A ** 2).sum() + 1e-9), c0))
    # Lag in env frames relative to each chunk's own position
    rel = np.array([v[0] for v in votes])
    strength = np.array([v[1] for v in votes])
    # Cluster: the lag (±60 ms) with the most total strength
    tol = int(0.06 * SR / ENV_HOP)
    support = [strength[np.abs(rel - r) <= tol].sum() for r in rel]
    anchor_i = int(np.argmax(support))
    anchor = int(rel[anchor_i]) * ENV_HOP
    if hint is not None:  # offset set by ear in the app: search around it instead
        anchor = int(hint)

    # Per-chunk sample-accurate offsets around the anchor, allowing up to ±1 s of drift/edits
    rows = []
    for t0 in range(0, len(orig_mono) - 3 * SR, 5 * SR):
        if np.sqrt(np.mean(orig_mono[t0:t0 + 3 * SR] ** 2)) < 1e-3:
            continue
        e0 = t0 // ENV_HOP
        w = int(3 * SR / ENV_HOP)
        r = int(SR / ENV_HOP)
        lo = e0 + anchor // ENV_HOP - r
        if lo < 0 or lo + w + 2 * r > Bk.shape[1]:
            continue
        lag_e, _ = multi_best_lag(Bk[:, lo:lo + w + 2 * r], Bo[:, e0:e0 + w])
        coarse = (lag_e + lo - e0) * ENV_HOP
        fine, match = refine(orig_mono, kara_mono, t0, coarse)
        if fine is not None:
            rows.append((t0 + 1.5 * SR, fine, match))
    good = [r for r in rows if r[2] > 0.3]
    global_lag = int(np.median([r[1] for r in good])) if good else anchor  # fallback only
    return global_lag, rows


def fit_offsets(rows, fallback):
    """Robust straight-line fit of offset vs time (handles constant delay and slight speed
    differences, ignores chunks that locked onto a repeated bar)."""
    pts = [(t, o, m) for t, o, m in rows if m > 0.1]
    info = {'matchStrength': round(float(np.median([r[2] for r in rows])) if rows else 0.0, 2)}
    if len(pts) < 3:
        info.update(offsetSec=round(fallback / SR, 3), speedPpm=0, inlierChunks=len(pts))
        return (lambda t: np.full(len(t), fallback, dtype=float)), info
    t = np.array([p[0] for p in pts]); o = np.array([p[1] for p in pts], dtype=float)
    i, j = np.triu_indices(len(t), 1)
    slope = float(np.median((o[j] - o[i]) / (t[j] - t[i])))  # Theil-Sen
    icpt = float(np.median(o - slope * t))
    inl = np.abs(o - (icpt + slope * t)) < 0.03 * SR
    if inl.sum() >= 3:
        slope, icpt = np.polyfit(t[inl], o[inl], 1)
    if abs(slope) < 1e-4:  # under 0.01%: treat as a constant delay
        icpt, slope = float(np.median(o[inl])) if inl.any() else icpt, 0.0
    info.update(offsetSec=round(float(icpt) / SR, 3), speedPpm=round(slope * 1e6), inlierChunks=int(inl.sum()))
    return (lambda tt: icpt + slope * tt), info


# ------------------------------------------------- alignment for re-recorded karaoke
# A karaoke channel's re-recording shares the song's chords and structure with the original
# but not its waveform, and its tempo can differ slightly. Beat-level fingerprints repeat every
# beat/bar, so they can lock on a beat or a bar off. Chords change more slowly and the whole
# progression of the song is unique, so align the chroma (pitch-class energy) sequences with
# DTW over the entire song, then nudge each region to the nearest beat with onset envelopes.
CH_HOP = 2048  # 93 ms


def chroma_seq(mono, shift=0):
    """12 x frames chroma, L2-normalized per frame; quiet frames are zero. shift rolls pitch classes."""
    f, _, Z = stft(mono, SR, nperseg=8192, noverlap=8192 - CH_HOP, boundary=None, padded=False)
    keep = (f > 55) & (f < 2000)
    pc = np.round(12 * np.log2(f[keep] / 440)).astype(int) % 12
    M = np.zeros((12, keep.sum())); M[pc, np.arange(keep.sum())] = 1
    P = np.abs(Z[keep]) ** 2
    C = np.sqrt(M @ P)
    # light smoothing over ~0.3 s so passing notes matter less than chords
    C = np.apply_along_axis(lambda r: np.convolve(r, np.ones(3) / 3, mode='same'), 1, C)
    energy = P.sum(0)
    C = np.roll(C, shift, axis=0)
    C = C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-12)
    C[:, energy < 1e-4 * np.percentile(energy, 95)] = 0
    return C


def local_dtw(S):
    """Best-scoring monotone path through similarity matrix S (orig x kara), free start and end
    on both sides (so extra intros/outros are skipped). Steps (1,1), (1,2), (2,1) keep the local
    tempo ratio between 1/2 and 2. Returns (path as array of (i, j), total score)."""
    n, m = S.shape
    B = np.zeros((n, m), dtype=np.int8)  # 0 start, 1 diag, 2 skip kara, 3 skip orig
    neg = np.full(m, -np.inf)
    prev1, prev2 = np.zeros(m), np.zeros(m)
    best, end = -np.inf, (0, 0)
    for i in range(n):
        d = np.concatenate([[-np.inf], prev1[:-1]]) if i > 0 else neg
        k = np.concatenate([[-np.inf, -np.inf], prev1[:-2]]) if i > 0 else neg
        o = np.concatenate([[-np.inf], prev2[:-1]]) if i > 1 else neg
        cand = np.stack([np.zeros(m), d, k, o])
        b = cand.argmax(0)
        row = S[i] + cand[b, np.arange(m)]
        B[i] = b
        jm = int(row.argmax())
        if row[jm] > best:
            best, end = float(row[jm]), (i, jm)
        prev2, prev1 = prev1, row
    i, j = end
    path = []
    while True:
        path.append((i, j))
        b = B[i, j]
        if b == 0:
            break
        i, j = (i - 1, j - 1) if b == 1 else (i - 1, j - 2) if b == 2 else (i - 2, j - 1)
    return np.array(path[::-1]), best


def chroma_align(orig_mono, kara_mono, log=lambda *a: None):
    """Map original time -> karaoke time for a re-recorded karaoke.

    Returns (t_orig seconds, t_kara seconds, info) as monotone arrays, or (None, None, info)."""
    Co = chroma_seq(orig_mono)
    hop = CH_HOP / SR

    def score_for(shift, step):
        Ck = chroma_seq(kara_mono, shift)
        a, b = Co[:, ::step], Ck[:, ::step]
        S = a.T @ b
        live = (np.abs(a).sum(0) > 0)[:, None] & (np.abs(b).sum(0) > 0)[None, :]
        mu, sd = S[live].mean(), S[live].std() + 1e-9
        Z = np.where(live, (S - mu) / sd - 1.0, -1.0)  # matched chords score well above typical pairs
        path, best = local_dtw(Z)
        return path, best, Ck, (mu, sd)

    # Which key? Mean chroma confuses a key with its fifth, so let the whole-song alignment decide.
    scores = []
    for sh in range(12):
        _, best, _, _ = score_for(sh, 4)
        scores.append(best)
    shift = int(np.argmax(scores))
    path, best, Ck, (mu, sd) = score_for(shift, 1)
    to, tk = path[:, 0] * hop, path[:, 1] * hop
    sims = (Co[:, path[:, 0]] * Ck[:, path[:, 1]]).sum(0)
    info = {'keyShift': shift if shift <= 6 else shift - 12, 'chordMatch': round(float(np.median(sims)), 2),
            'alignedSec': round(float(to[-1] - to[0]), 1)}
    # Smooth: the offset (tk - to) is piecewise near-linear; a 6 s running median removes DTW jitter.
    w = max(1, int(6 / hop))
    off = tk - to
    sm = np.array([np.median(off[max(0, q - w // 2):q + w // 2 + 1]) for q in range(len(off))])
    t_orig = np.arange(to[0], to[-1], 1.0)
    off1 = np.interp(t_orig, to, sm)
    off1 = beat_refine(orig_mono, kara_mono, t_orig, off1)
    t_kara = t_orig + off1
    t_kara = np.maximum.accumulate(t_kara)  # keep it monotone
    span = to[-1] - to[0]
    info['offsetSec'] = round(float(t_kara[0] - t_orig[0]), 3)
    if len(t_orig) > 2:
        info['speedPpm'] = round(float(np.polyfit(t_orig, t_kara - t_orig, 1)[0] * 1e6))
    log(f'Chord alignment: key {info["keyShift"]:+d}, chord match {info["chordMatch"]:.2f} over {span:.0f}s')
    return t_orig, t_kara, info


def beat_refine(orig_mono, kara_mono, t_orig, off, win=6.0, radius=0.2):
    """Nudge the chord-level offset curve (seconds) to where the onsets line up, within ±radius
    (under half a beat up to ~150 BPM, so it can't jump to a neighbouring beat)."""
    eo, ek = onset_env(orig_mono), onset_env(kara_mono)
    fr = SR / ENV_HOP
    w, r = int(win * fr), int(radius * fr)
    pts_t, pts_o = [], []
    for t0 in np.arange(t_orig[0], t_orig[-1] - win, win / 2):
        o0 = float(np.interp(t0 + win / 2, t_orig, off))
        a0 = int(t0 * fr)
        b0 = int((t0 + o0) * fr) - r
        if a0 < 0 or b0 < 0 or a0 + w > len(eo) or b0 + w + 2 * r > len(ek):
            continue
        A = eo[a0:a0 + w]
        Bk = ek[b0:b0 + w + 2 * r]
        c = np.array([np.dot(A, Bk[q:q + w]) for q in range(2 * r + 1)])
        c /= (np.linalg.norm(A) * np.sqrt(np.convolve(Bk ** 2, np.ones(w), 'valid')) + 1e-9)
        q = int(np.argmax(c))
        if c[q] > 0.2 and c[q] - np.median(c) > 0.1 and 0 < q < 2 * r:
            pts_t.append(t0 + win / 2); pts_o.append(o0 + (q - r) / fr)
    if len(pts_t) < 3:
        return off
    pts_t, pts_o = np.array(pts_t), np.array(pts_o)
    # Most re-recordings hold one steady tempo, so the onset-refined points should sit on a line
    # (constant delay + small speed difference). Fit it robustly and use it wherever the chord
    # path agrees with it; keep the local fit only where the karaoke is edited (path leaves the line).
    i, j = np.triu_indices(len(pts_t), 1)
    slope = float(np.median((pts_o[j] - pts_o[i]) / (pts_t[j] - pts_t[i] + 1e-9)))
    icpt = float(np.median(pts_o - slope * pts_t))
    inl = np.abs(pts_o - (icpt + slope * pts_t)) < 0.06
    if inl.sum() >= 3:
        slope, icpt = np.polyfit(pts_t[inl], pts_o[inl], 1)
    line = icpt + slope * t_orig
    corr = pts_o - np.interp(pts_t, t_orig, off)
    sm = np.array([np.median(corr[max(0, q - 2):q + 3]) for q in range(len(corr))])
    local = off + np.interp(t_orig, pts_t, sm)
    if inl.mean() < 0.5:
        return local
    on_line = np.abs(off - line) < 0.4
    return np.where(on_line, line, local)


def map_contour(c, t_orig, t_kara, start_sec):
    """Resample a contour from the original's timeline onto the karaoke's, frame i at
    start_sec + i*hop in the karaoke. Outside the aligned span the edge offsets carry on."""
    hop = c['hopSec']
    end_k = t_kara[-1] + (len(c['midi']) * hop - t_orig[-1])
    n = int(np.ceil((end_k - start_sec) / hop))
    tk = start_sec + np.arange(n) * hop
    to = np.interp(tk, t_kara, t_orig, left=np.nan, right=np.nan)
    lo, hi = tk < t_kara[0], tk > t_kara[-1]
    to[lo] = tk[lo] - (t_kara[0] - t_orig[0])
    to[hi] = tk[hi] - (t_kara[-1] - t_orig[-1])
    idx = np.round(to / hop).astype(int)
    ok = (idx >= 0) & (idx < len(c['midi']))
    midi = [c['midi'][q] if g else None for q, g in zip(idx, ok)]
    db = [c['db'][q] if g else None for q, g in zip(idx, ok)]
    return {'hopSec': hop, 'midi': midi, 'db': db}


def key_shift(orig_mono, kara_mono):
    """Semitone shift that best maps karaoke chroma onto the original's (0 = same key)."""
    def chroma(x):
        f, _, Z = stft(x[: 120 * SR], SR, nperseg=4096, noverlap=2048)
        P = (np.abs(Z) ** 2).sum(1)
        keep = (f > 60) & (f < 2000)
        pc = np.round(12 * np.log2(f[keep] / 440)).astype(int) % 12
        v = np.bincount(pc, weights=P[keep], minlength=12)
        return v / (np.linalg.norm(v) + 1e-12)
    a, b = chroma(orig_mono), chroma(kara_mono)
    scores = [float(np.dot(a, np.roll(b, s))) for s in range(12)]
    best = int(np.argmax(scores))
    return (best if best <= 6 else best - 12), scores[0], scores[best]


# ---------------------------------------------------------------- subtraction
NFFT, HOP = 2048, 512


def subtract(orig, kara_aligned, block_sec=8.0):
    """Remove the instrumental from the original.

    Returns (vocal mono, leak_db, present) where present[i] says whether STFT frame i
    (hop HOP) has clearly more energy than the expected instrumental leftovers.
    """
    out = []
    ratios = []
    eRs, eBs = [], []
    for ch in range(2):
        _, _, O = stft(orig[:, ch], SR, nperseg=NFFT, noverlap=NFFT - HOP)
        _, _, K = stft(kara_aligned[:, ch], SR, nperseg=NFFT, noverlap=NFFT - HOP)
        n = min(O.shape[1], K.shape[1])
        O, K = O[:, :n], K[:, :n]
        B = max(8, int(block_sec * SR / HOP))
        R = np.empty_like(O)
        HK = np.empty_like(O)
        for s in range(0, n, B // 2):  # 50% overlapping blocks, later block wins on overlap
            sl = slice(max(0, s - B // 4), min(n, s + B))
            H = (O[:, sl] * np.conj(K[:, sl])).sum(1) / ((np.abs(K[:, sl]) ** 2).sum(1) + 1e-9)
            w = slice(s, min(n, s + B // 2))
            HK[:, w] = H[:, None] * K[:, w]
            R[:, w] = O[:, w] - HK[:, w]
        # How much instrumental survives: compare the residual with the instrumental we
        # subtracted, in the frames where that ratio is lowest. Those are the unsung parts
        # (intros, breaks), which every real song has a few of.
        eR = (np.abs(R) ** 2).sum(0)
        eB = (np.abs(HK) ** 2).sum(0)
        busy = eB > np.percentile(eB, 30)
        ratio = eR[busy] / (eB[busy] + 1e-12)
        leak = np.percentile(ratio, 5) if ratio.size else 1.0
        ratios.append(leak)
        eRs.append(eR); eBs.append(eB)
        # Wiener-style cleanup of what's left of the backing
        resid_backing = leak * np.abs(HK) ** 2
        G = np.maximum(0, np.abs(R) ** 2 - 2 * resid_backing) / (np.abs(R) ** 2 + 1e-12)
        _, v = istft(R * np.sqrt(G), SR, nperseg=NFFT, noverlap=NFFT - HOP)
        out.append(v[: len(orig)])
    vocal = (out[0] + out[1]) / 2
    leak = np.mean(ratios)
    eR, eB = eRs[0] + eRs[1], eBs[0] + eBs[1]
    present = eR > 6 * leak * eB + 1e-3 * np.percentile(eR, 99)
    return vocal, 10 * np.log10(leak + 1e-12), present


def warp(kara, offsets_at, n_out):
    """Resample karaoke onto the original's timeline given offset(t) in samples."""
    t = np.arange(n_out)
    src = t + offsets_at(t)
    idx = np.arange(len(kara))
    return np.stack([np.interp(src, idx, kara[:, c], left=0, right=0) for c in range(2)], axis=1)


# ---------------------------------------------------------------- demucs fallback
def demucs_stems(path, cache):
    """(vocals mono, accompaniment mono) from Demucs, reusing an earlier run's files; None if unavailable."""
    out = os.path.join(cache, 'demucs')
    stem = os.path.splitext(os.path.basename(path))[0]
    d = os.path.join(out, 'htdemucs', stem)
    voc, acc = os.path.join(d, 'vocals.wav'), os.path.join(d, 'no_vocals.wav')
    if not (os.path.exists(voc) and os.path.exists(acc)):
        if not shutil.which('demucs') and subprocess.run([sys.executable, '-c', 'import demucs'],
                                                          capture_output=True).returncode != 0:
            return None
        subprocess.run([sys.executable, '-m', 'demucs', '--two-stems', 'vocals', '-n', 'htdemucs', '-o', out, path],
                       check=True)
    return load(voc).mean(1), load(acc).mean(1)


def demucs_vocal(path, cache):
    st = demucs_stems(path, cache)
    return None if st is None else st[0]


# ---------------------------------------------------------------- contour
def contour(vocal):
    with tempfile.NamedTemporaryFile(suffix='.f32', delete=False) as f:
        f.write(vocal.astype(np.float32).tobytes())
        tmp = f.name
    try:
        res = subprocess.run(['node', os.path.join(HERE, 'contour.mjs'), tmp, str(SR)],
                             check=True, capture_output=True, text=True)
    finally:
        os.unlink(tmp)
    return json.loads(res.stdout)


def write_wav(path, x):
    x = np.clip(x / (np.abs(x).max() + 1e-9) * 0.9, -1, 1)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '1', '-i', '-', path],
                   input=x.astype(np.float32).tobytes(), check=True)


# ---------------------------------------------------------------- main
def build(args):
    cache = args.cache
    os.makedirs(cache, exist_ok=True)
    log = lambda *a: print(*a, file=sys.stderr)
    orig_path = fetch(args.original, cache)
    orig = load(orig_path)
    orig_mono = orig.mean(1)
    diag = {}
    kara_mono = None
    if args.karaoke:
        kara = load(fetch(args.karaoke, cache))
        kara_mono = kara.mean(1)
        user_offset = getattr(args, 'offset', None)
        hint = None if user_offset is None else int(round(user_offset * SR))
        lag, rows = align(orig_mono, kara_mono, hint)
        offsets_at, info = fit_offsets(rows, lag)
        same_master = info['matchStrength'] >= 0.3 and info['inlierChunks'] >= 0.5 * max(1, len(rows))
        if not same_master and args.method != 'subtract':
            return build_rerecording(args, orig_path, orig_mono, kara_mono, user_offset, info, log)
        if hint is not None:
            if info['matchStrength'] < 0.15:
                # Different recordings: the waveform can't be trusted, the ear can.
                log(f'Waveform match is low ({info["matchStrength"]:.2f}), so using your offset of {user_offset:.2f}s as is')
                offsets_at = lambda t: np.full(len(t), hint, dtype=float)
                info.update(offsetSec=round(user_offset, 3), speedPpm=0)
            elif abs(info['offsetSec'] - user_offset) > 0.03:
                log(f'Refined your offset {user_offset:.2f}s -> {info["offsetSec"]:.3f}s from the waveforms')
        diag.update(info)
        log(f'Alignment: original t=0 is at {diag["offsetSec"]:.3f}s in the karaoke track'
            f' ({info["inlierChunks"]}/{len(rows)} chunks agree, waveform match {info["matchStrength"]:.2f})')
        if abs(info['speedPpm']) > 300:
            log(f'  karaoke runs {info["speedPpm"] / 1e4:+.2f}% faster/slower; compensating')
        shift, s0, sb = key_shift(orig_mono, kara_mono)
        diag['keyShift'] = shift
        if shift:
            log(f'Key check: karaoke looks {shift:+d} semitones from the original ({s0:.2f} vs {sb:.2f})')
        aligned = warp(kara, offsets_at, len(orig))
        vocal, leak_db, present = subtract(orig, aligned)
        diag['leakDb'] = round(float(leak_db), 1)
        verdict = 'good' if leak_db < -12 and not shift else 'marginal' if leak_db < -6 and not shift else 'failed'
        diag['subtraction'] = verdict
        log(f'Subtraction: instrumental leak ≈ {leak_db:.1f} dB in unsung parts -> {verdict}')
        method = 'subtract'
        if verdict == 'failed' and args.method != 'subtract':
            log('Subtraction failed (probably a re-recorded karaoke version, a different master or key).')
            dv = demucs_vocal(orig_path, cache)
            if dv is not None:
                vocal, method = dv, 'demucs'
            else:
                log('Demucs not installed (pip install demucs), keeping the subtraction result.')
    else:
        vocal = demucs_vocal(orig_path, cache) if args.method != 'subtract' else None
        if vocal is None:
            sys.exit('No --karaoke given and Demucs is not available.')
        method, diag['offsetSec'] = 'demucs', 0.0

    if args.method == 'demucs' and method != 'demucs':
        dv = demucs_vocal(orig_path, cache)
        if dv is None:
            sys.exit('Demucs requested but not installed: pip install demucs')
        vocal, method = dv, 'demucs'

    write_wav(os.path.join(cache, 'vocal_preview.wav'), vocal)
    log(f'Vocal preview written to {os.path.join(cache, "vocal_preview.wav")} (listen to it!)')
    c = contour(vocal)
    if method == 'subtract':
        # Unvoice frames where the "vocal" is really just instrumental leftovers
        for i in range(len(c['midi'])):
            k = min(len(present) - 1, int(round(i * c['hopSec'] * SR / HOP)))
            if not present[max(0, k - 1):k + 2].any():
                c['midi'][i] = None
    voiced = sum(m is not None for m in c['midi']) / max(1, len(c['midi']))
    diag['voicedFraction'] = round(voiced, 2)
    log(f'Pitch contour: {len(c["midi"])} frames, {voiced:.0%} voiced')

    play = args.karaoke if args.play == 'karaoke' and args.karaoke else args.original
    pack = {
        'version': 1,
        'title': args.title,
        'youtubeId': youtube_id(play),
        'originalId': youtube_id(args.original),
        # Seconds into the played video where the reference contour starts
        'startSec': diag['offsetSec'] if play is args.karaoke else 0.0,
        'hopSec': c['hopSec'],
        'method': method,
        'diagnostics': diag,
        'midi': c['midi'],
        'db': c['db'],
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(pack, f, separators=(',', ':'))
    log(f'Wrote {args.out}')
    add_to_index(args.out, pack)
    return pack


def build_rerecording(args, orig_path, orig_mono, kara_mono, user_offset, wave_info, log):
    """Karaoke is its own recording: take the vocal from Demucs and line it up by chords."""
    log(f'Waveforms don\'t match (match {wave_info["matchStrength"]:.2f}, {wave_info["inlierChunks"]} chunks agree): '
        'treating the karaoke as a re-recording.')
    stems = demucs_stems(orig_path, args.cache)
    if stems is None:
        sys.exit('This karaoke is a re-recording, so the vocal needs Demucs: pip install demucs')
    vocal, accomp = stems
    # Line the karaoke up with the original's instrumental stem: same parts, no singing in the way.
    t_orig, t_kara, info = chroma_align(accomp, kara_mono, log)
    start = float(info['offsetSec'])  # original's 0:00 in karaoke seconds (edge offset)
    if user_offset is not None and abs(start - user_offset) > 0.5:
        log(f'Note: your offset {user_offset:.2f}s differs from the chord alignment ({start:.2f}s); using the alignment.')
    diag = {'alignment': 'chords', 'waveMatch': wave_info['matchStrength'], **info, 'subtraction': 'skipped'}
    log(f'Alignment: original t=0 is at {start:.3f}s in the karaoke track; speed {info.get("speedPpm", 0) / 1e4:+.2f}%')
    write_wav(os.path.join(args.cache, 'vocal_preview.wav'), vocal)
    c = contour(vocal)
    voiced = sum(m is not None for m in c['midi']) / max(1, len(c['midi']))
    diag['voicedFraction'] = round(voiced, 2)
    c = map_contour(c, t_orig, t_kara, start)
    log(f'Pitch contour: {len(c["midi"])} frames, {voiced:.0%} voiced, mapped onto the karaoke timing')
    step = max(1, len(t_orig) // 600)
    pack = {
        'version': 1,
        'title': args.title,
        'youtubeId': youtube_id(args.karaoke),
        'originalId': youtube_id(args.original),
        'startSec': round(start, 3),
        'hopSec': c['hopSec'],
        'method': 'demucs',
        'diagnostics': diag,
        # [karaoke s, original s] pairs, so the app's sync check can follow tempo differences
        'syncMap': [[round(float(a), 3), round(float(b), 3)] for a, b in zip(t_kara[::step], t_orig[::step])],
        'midi': c['midi'],
        'db': c['db'],
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(pack, f, separators=(',', ':'))
    log(f'Wrote {args.out}')
    add_to_index(args.out, pack)
    return pack


def add_to_index(out, pack):
    """List the pack in songs/index.json when it was written into the app's songs folder."""
    songs = os.path.dirname(os.path.abspath(out))
    if songs != os.path.join(REPO, 'songs'):
        return
    path = os.path.join(songs, 'index.json')
    try:
        with open(path) as f:
            index = json.load(f)
    except (OSError, ValueError):
        index = []
    entry = {'file': os.path.basename(out), 'title': pack['title'],
             'karaoke': pack['youtubeId'], 'original': pack['originalId']}
    index = [e for e in index if e.get('file') != entry['file']] + [entry]
    with open(path, 'w') as f:
        json.dump(sorted(index, key=lambda e: e['title'].lower()), f, indent=2)
    print(f'Added to {path}. Commit songs/ to publish it.', file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--original', required=True, help='YouTube URL or audio file of the original song')
    p.add_argument('--karaoke', help='YouTube URL or audio file of the karaoke/instrumental version')
    p.add_argument('--play', choices=['karaoke', 'original'], default='karaoke', help='which video the app plays')
    p.add_argument('--method', choices=['auto', 'subtract', 'demucs'], default='auto')
    p.add_argument('--offset', type=float, help="seconds into the karaoke video where the original's 0:00 is "
                   '(from the sync check in the app); used as the starting point for alignment')
    p.add_argument('--title', required=True)
    p.add_argument('--out', help='output JSON (default songs/<slug>.json)')
    p.add_argument('--cache', default=os.path.join(REPO, '.cache'), help='download/scratch folder')
    args = p.parse_args()
    if not args.out:
        slug = re.sub(r'[^a-z0-9]+', '-', args.title.lower()).strip('-')
        args.out = os.path.join(REPO, 'songs', slug + '.json')
    build(args)


if __name__ == '__main__':
    main()
