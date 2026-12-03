// Pure DSP: feature extraction (YIN pitch + loudness), DTW alignment, scoring.
// No DOM dependencies, so it runs in the browser and in Node tests.

export const FEATURE_SR = 16000;   // analysis sample rate
export const HOP = 320;            // 20 ms hop at 16 kHz
export const WIN = 1024;           // 64 ms analysis window
export const HOP_SEC = HOP / FEATURE_SR;
const MIN_F0 = 70, MAX_F0 = 1000;
const YIN_THRESHOLD = 0.15;
const SILENCE_DB = -50;

/** Linear-interpolation resample of a mono Float32Array to FEATURE_SR (with a crude box low-pass). */
export function resample(input, srcRate, dstRate = FEATURE_SR) {
  if (srcRate === dstRate) return Float32Array.from(input);
  const ratio = srcRate / dstRate;
  const outLen = Math.floor(input.length / ratio);
  const out = new Float32Array(outLen);
  const box = Math.max(1, Math.round(ratio)); // average over ~ratio samples to limit aliasing
  for (let i = 0; i < outLen; i++) {
    const center = i * ratio;
    const start = Math.max(0, Math.floor(center - box / 2));
    const end = Math.min(input.length, start + box);
    let s = 0;
    for (let k = start; k < end; k++) s += input[k];
    out[i] = s / (end - start || 1);
  }
  return out;
}

/** YIN pitch estimate for one frame. Returns Hz, or 0 if unvoiced. */
export function yinFrame(buf, offset, sr = FEATURE_SR) {
  const W = WIN / 2;
  const tauMin = Math.floor(sr / MAX_F0);
  const tauMax = Math.min(Math.ceil(sr / MIN_F0), W);
  const d = new Float32Array(tauMax + 1);
  for (let tau = 1; tau <= tauMax; tau++) {
    let sum = 0;
    for (let j = 0; j < W; j++) {
      const diff = buf[offset + j] - buf[offset + j + tau];
      sum += diff * diff;
    }
    d[tau] = sum;
  }
  // Cumulative mean normalized difference
  let running = 0;
  d[0] = 1;
  for (let tau = 1; tau <= tauMax; tau++) {
    running += d[tau];
    d[tau] = running > 0 ? (d[tau] * tau) / running : 1;
  }
  let tau = -1;
  for (let t = tauMin; t <= tauMax; t++) {
    if (d[t] < YIN_THRESHOLD) {
      while (t + 1 <= tauMax && d[t + 1] < d[t]) t++;
      tau = t;
      break;
    }
  }
  if (tau < 0) return 0;
  // Parabolic interpolation
  let better = tau;
  if (tau > 1 && tau < tauMax) {
    const a = d[tau - 1], b = d[tau], c = d[tau + 1];
    const denom = a + c - 2 * b;
    if (denom !== 0) better = tau + (a - c) / (2 * denom);
  }
  return sr / better;
}

export const hzToMidi = (hz) => 69 + 12 * Math.log2(hz / 440);

/**
 * Extract per-frame features from mono audio.
 * Returns { midi: Float32Array (NaN = unvoiced), db: Float32Array, n }.
 */
export function extractFeatures(samples, srcRate, onProgress) {
  const x = resample(samples, srcRate);
  const n = Math.max(0, Math.floor((x.length - WIN) / HOP) + 1);
  const midi = new Float32Array(n);
  const db = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const off = i * HOP;
    let e = 0;
    for (let j = 0; j < WIN; j++) e += x[off + j] * x[off + j];
    const rmsDb = 10 * Math.log10(e / WIN + 1e-12);
    db[i] = rmsDb;
    if (rmsDb < SILENCE_DB) { midi[i] = NaN; continue; }
    const f0 = yinFrame(x, off);
    midi[i] = f0 > 0 ? hzToMidi(f0) : NaN;
    if (onProgress && i % 500 === 0) onProgress(i / n);
  }
  cleanContour(midi);
  fixOctaveJumps(midi);
  return { midi, db, n };
}

/** Median-smooth pitch and drop isolated voiced blips (<3 frames) and octave spikes. */
function cleanContour(midi) {
  const n = midi.length;
  const copy = Float32Array.from(midi);
  for (let i = 0; i < n; i++) {
    if (Number.isNaN(copy[i])) continue;
    const w = [];
    for (let k = i - 2; k <= i + 2; k++) if (k >= 0 && k < n && !Number.isNaN(copy[k])) w.push(copy[k]);
    if (w.length < 3) { midi[i] = NaN; continue; }
    w.sort((a, b) => a - b);
    midi[i] = w[w.length >> 1];
  }
}

/**
 * Undo the tracker's octave slips. Pitch trackers sometimes lock onto the 2nd harmonic (or half
 * the pitch) for a moment, which shows up as a short run of frames almost exactly 12 semitones
 * away from the pitch on both sides. Such runs are moved back into their neighbours' octave.
 * A run that lasts longer than maxFrames (160 ms by default) is kept as a real octave leap.
 */
export function fixOctaveJumps(midi, maxFrames = 8) {
  const n = midi.length;
  const runs = [];
  let start = -1;
  for (let i = 0; i <= n; i++) {
    const v = i < n ? midi[i] : NaN;
    const continues = start >= 0 && !Number.isNaN(v) && Math.abs(v - midi[i - 1]) < 1.5;
    if (start >= 0 && !continues) { runs.push([start, i - 1]); start = -1; }
    if (start < 0 && !Number.isNaN(v)) start = i;
  }
  const med = (a, b) => { const x = Array.from(midi.subarray(a, b + 1)).sort((p, q) => p - q); return x[x.length >> 1]; };
  for (let r = 0; r < runs.length; r++) {
    const [a, b] = runs[r];
    const len = b - a + 1;
    if (len > maxFrames) continue;
    const m = med(a, b);
    const ks = [];
    const prev = runs[r - 1], next = runs[r + 1];
    // Neighbours must be close in time and longer (more trustworthy) than the slip
    if (prev && a - prev[1] <= 3 && prev[1] - prev[0] + 1 > len) ks.push(m - midi[prev[1]]);
    if (next && next[0] - b <= 3 && next[1] - next[0] + 1 > len) ks.push(m - midi[next[0]]);
    if (!ks.length) continue;
    const k = Math.round(ks[0] / 12);
    if (k === 0) continue;
    if (!ks.every((d) => Math.round(d / 12) === k && Math.abs(d - 12 * k) < 1.5)) continue;
    for (let i = a; i <= b; i++) midi[i] -= 12 * k;
  }
  return midi;
}

/**
 * Live version for the pitch shown while singing: a sudden jump of about an octave is held in the
 * previous octave until it has lasted holdSec, so a momentary slip never flickers on screen.
 */
export function makeOctaveStabilizer(holdSec = 0.16) {
  let last = NaN, lastT = -Infinity, pendingK = 0, pendingSince = 0;
  return (t, m) => {
    if (Number.isNaN(m)) return m;
    if (Number.isNaN(last) || t - lastT > 0.15) { last = m; lastT = t; pendingK = 0; return m; }
    const k = Math.round((m - last) / 12);
    if (k !== 0 && Math.abs(m - last - 12 * k) < 1.5) {
      if (pendingK !== k) { pendingK = k; pendingSince = t; }
      if (t - pendingSince < holdSec) { lastT = t; return m - 12 * k; } // looks like a slip: hold
    }
    pendingK = 0; last = m; lastT = t;
    return m;
  };
}

/** Smallest pitch difference in semitones allowing octave errors: in [-6, 6]. */
export function octaveFoldedDiff(user, ref) {
  let d = user - ref;
  d = ((d % 12) + 18) % 12 - 6;
  return d;
}

function zscore(arr, mask) {
  let s = 0, s2 = 0, c = 0;
  for (let i = 0; i < arr.length; i++) if (!mask || mask[i]) { s += arr[i]; s2 += arr[i] * arr[i]; c++; }
  const mean = c ? s / c : 0;
  const sd = c ? Math.sqrt(Math.max(1e-9, s2 / c - mean * mean)) : 1;
  return Float32Array.from(arr, (v) => (v - mean) / sd);
}

/**
 * Banded DTW between reference features and user features.
 * offsetFrames: expected user lag (latency) in frames; band: half-width in frames.
 * Returns path as array of [refIdx, userIdx].
 */
export function dtwAlign(ref, user, { offsetFrames = 0, band = 15 } = {}) {
  const N = ref.n, M = user.n;
  const rL = zscore(ref.db), uL = zscore(user.db);
  const cost = (i, j) => {
    const a = ref.midi[i], b = user.midi[j];
    const av = !Number.isNaN(a), bv = !Number.isNaN(b);
    let c;
    if (av && bv) c = Math.min(Math.abs(octaveFoldedDiff(b, a)), 3) / 3;   // 0..1
    else if (av !== bv) c = 0.6;
    else c = 0.1;
    return c + 0.3 * Math.min(Math.abs(rL[i] - uL[j]), 3) / 3;
  };
  const W = 2 * band + 1;
  const INF = 1e18;
  const D = new Float64Array(N * W).fill(INF);
  const lo = (i) => Math.round(i + offsetFrames) - band; // user index at band column 0
  const at = (i, j) => { const k = j - lo(i); return k >= 0 && k < W && j >= 0 && j < M ? i * W + k : -1; };
  for (let i = 0; i < N; i++) {
    for (let k = 0; k < W; k++) {
      const j = lo(i) + k;
      if (j < 0 || j >= M) continue;
      const c = cost(i, j);
      let best = INF;
      if (i === 0 && j <= lo(0) + W) best = 0; // free start within the band
      if (i > 0) {
        const p1 = at(i - 1, j - 1), p2 = at(i - 1, j);
        if (p1 >= 0) best = Math.min(best, D[p1]);
        if (p2 >= 0) best = Math.min(best, D[p2] + 0.05);
      }
      const p3 = at(i, j - 1);
      if (p3 >= 0) best = Math.min(best, D[p3] + 0.05);
      D[i * W + k] = best + c;
    }
  }
  // Free end: best cell on the last reference row
  let i = N - 1, bestK = -1, bestV = INF;
  for (let k = 0; k < W; k++) if (D[i * W + k] < bestV) { bestV = D[i * W + k]; bestK = k; }
  if (bestK < 0) return [];
  let j = lo(i) + bestK;
  const path = [];
  while (i >= 0 && j >= 0) {
    path.push([i, j]);
    if (i === 0) break;
    const cands = [[i - 1, j - 1], [i - 1, j], [i, j - 1]];
    let next = null, nv = INF;
    for (const [a, b] of cands) { const p = at(a, b); if (p >= 0 && D[p] < nv) { nv = D[p]; next = [a, b]; } }
    if (!next) break;
    [i, j] = next;
  }
  return path.reverse();
}

/** Estimate global latency (user lag, in frames) by cross-correlating loudness envelopes. */
export function estimateLag(ref, user, maxLagFrames = 25) {
  const r = zscore(ref.db), u = zscore(user.db);
  let best = 0, bestV = -Infinity;
  for (let lag = 0; lag <= maxLagFrames; lag++) {
    let s = 0, c = 0;
    for (let i = 0; i < r.length && i + lag < u.length; i++) {
      if (Number.isNaN(ref.midi[i])) continue; // only where the reference is singing
      s += r[i] * u[i + lag]; c++;
    }
    const v = c ? s / c : -Infinity;
    if (v > bestV) { bestV = v; best = lag; }
  }
  return best;
}

/** Split the reference into phrases at unvoiced gaps longer than minGapSec. */
export function findPhrases(ref, minGapSec = 0.25, minLenSec = 0.4) {
  const gap = Math.round(minGapSec / HOP_SEC), minLen = Math.round(minLenSec / HOP_SEC);
  const phrases = [];
  let start = -1, lastVoiced = -1;
  for (let i = 0; i < ref.n; i++) {
    if (!Number.isNaN(ref.midi[i])) {
      if (start < 0) start = i;
      else if (i - lastVoiced > gap) {
        if (lastVoiced - start >= minLen) phrases.push([start, lastVoiced]);
        start = i;
      }
      lastVoiced = i;
    }
  }
  if (start >= 0 && lastVoiced - start >= minLen) phrases.push([start, lastVoiced]);
  return phrases;
}

function pearson(a, b) {
  const n = a.length;
  if (n < 3) return 0;
  let ma = 0, mb = 0;
  for (let i = 0; i < n; i++) { ma += a[i]; mb += b[i]; }
  ma /= n; mb /= n;
  let num = 0, da = 0, dbb = 0;
  for (let i = 0; i < n; i++) { const x = a[i] - ma, y = b[i] - mb; num += x * y; da += x * x; dbb += y * y; }
  return da > 0 && dbb > 0 ? num / Math.sqrt(da * dbb) : 0;
}

function smooth(arr, radius) {
  const out = new Float32Array(arr.length);
  for (let i = 0; i < arr.length; i++) {
    let s = 0, c = 0;
    for (let k = i - radius; k <= i + radius; k++) if (k >= 0 && k < arr.length) { s += arr[k]; c++; }
    out[i] = s / c;
  }
  return out;
}

export const WEIGHTS = { pitch: 0.5, timing: 0.3, loudness: 0.2 };

/**
 * Score a take. Returns overall + sub-scores (0-100), per-phrase feedback,
 * and the aligned user contour (user pitch mapped onto reference time) for plotting.
 */
export function scoreTake(ref, user) {
  const roughLag = estimateLag(ref, user);
  const path = dtwAlign(ref, user, { offsetFrames: roughLag, band: 15 });
  // For each reference frame keep the first matched user frame.
  const match = new Int32Array(ref.n).fill(-1);
  for (const [i, j] of path) if (match[i] < 0) match[i] = j;
  // Refine latency: median warp offset over sung frames. Timing is judged relative to this,
  // so a constant device/Bluetooth delay never costs points.
  const offs = [];
  for (let i = 0; i < ref.n; i++) if (match[i] >= 0 && !Number.isNaN(ref.midi[i])) offs.push(match[i] - i);
  offs.sort((a, b) => a - b);
  const lag = offs.length ? offs[offs.length >> 1] : roughLag;

  const alignedMidi = new Float32Array(ref.n).fill(NaN);
  const centsErr = new Float32Array(ref.n).fill(NaN);
  const credit = new Float32Array(ref.n).fill(NaN);
  const offsetMs = new Float32Array(ref.n).fill(NaN);
  const refSm = smooth(ref.db, 5), userSm = smooth(user.db, 5);

  for (let i = 0; i < ref.n; i++) {
    const j = match[i];
    if (j < 0) continue;
    offsetMs[i] = (j - i - lag) * HOP_SEC * 1000; // + = late (dragging), - = early (rushing)
    if (Number.isNaN(ref.midi[i])) continue;
    const u = user.midi[j];
    if (Number.isNaN(u)) { credit[i] = 0; continue; }
    const d = octaveFoldedDiff(u, ref.midi[i]);
    alignedMidi[i] = ref.midi[i] + d; // show user's pitch class near the reference line
    const c = Math.abs(d) * 100;
    centsErr[i] = d * 100;
    credit[i] = c <= 50 ? 1 : Math.max(0, 1 - (c - 50) / 150); // full marks within 50c, zero at 200c
  }

  const phrases = findPhrases(ref).map(([s, e]) => {
    let cr = 0, crN = 0, ce = 0, ceN = 0, off = 0, offN = 0;
    const lr = [], lu = [];
    for (let i = s; i <= e; i++) {
      if (!Number.isNaN(credit[i])) { cr += credit[i]; crN++; }
      if (!Number.isNaN(centsErr[i])) { ce += centsErr[i]; ceN++; }
      if (!Number.isNaN(offsetMs[i]) && !Number.isNaN(ref.midi[i])) { off += offsetMs[i]; offN++; }
      if (match[i] >= 0) { lr.push(refSm[i]); lu.push(userSm[match[i]]); }
    }
    const pitch = crN ? cr / crN : 0;
    const bias = ceN ? ce / ceN : 0;
    const timing = offN ? off / offN : 0;
    const tags = [];
    if (ceN > crN * 0.3) {
      if (bias < -30) tags.push('flat');
      else if (bias > 30) tags.push('sharp');
    }
    if (timing > 80) tags.push('dragging');
    else if (timing < -80) tags.push('rushing');
    if (!crN || ceN < crN * 0.5) tags.push('missed notes');
    return {
      startSec: s * HOP_SEC, endSec: e * HOP_SEC,
      pitch: Math.round(pitch * 100), biasCents: Math.round(bias),
      timingMs: Math.round(timing), loudnessCorr: pearson(lr, lu), tags,
    };
  });

  // Sub-scores over the whole song
  let cr = 0, crN = 0, absOff = 0, offN = 0;
  const lr = [], lu = [];
  for (let i = 0; i < ref.n; i++) {
    if (Number.isNaN(ref.midi[i])) continue;
    if (!Number.isNaN(credit[i])) { cr += credit[i]; crN++; }
    if (!Number.isNaN(offsetMs[i])) { absOff += Math.abs(offsetMs[i]); offN++; }
    if (match[i] >= 0) { lr.push(refSm[i]); lu.push(userSm[match[i]]); }
  }
  const pitchScore = crN ? (cr / crN) * 100 : 0;
  const meanAbsOff = offN ? absOff / offN : 999;
  // Timing only counts where pitch is roughly right, otherwise singing nothing would score well.
  const timingScore = Math.max(0, 1 - Math.max(0, meanAbsOff - 30) / 220) * 100 * Math.min(1, pitchScore / 50);
  const loudnessScore = Math.max(0, pearson(lr, lu)) * 100;
  const overall = WEIGHTS.pitch * pitchScore + WEIGHTS.timing * timingScore + WEIGHTS.loudness * loudnessScore;

  return {
    overall: Math.round(overall),
    pitch: Math.round(pitchScore),
    timing: Math.round(timingScore),
    loudness: Math.round(loudnessScore),
    latencyMs: Math.round(lag * HOP_SEC * 1000),
    meanAbsOffsetMs: Math.round(meanAbsOff),
    phrases, alignedMidi, offsetMs,
  };
}
