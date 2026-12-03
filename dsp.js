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

/** Cumulative mean normalized difference function (YIN steps 1-3) for one frame. */
function cmndf(buf, offset, sr) {
  const W = WIN / 2;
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
  let running = 0;
  d[0] = 1;
  for (let tau = 1; tau <= tauMax; tau++) {
    running += d[tau];
    d[tau] = running > 0 ? (d[tau] * tau) / running : 1;
  }
  return d;
}

function refineTau(d, tau) {
  if (tau > 1 && tau < d.length - 1) {
    const a = d[tau - 1], b = d[tau], c = d[tau + 1];
    const denom = a + c - 2 * b;
    if (denom !== 0) return tau + (a - c) / (2 * denom);
  }
  return tau;
}

/** YIN pitch estimate for one frame. Returns Hz, or 0 if unvoiced. */
export function yinFrame(buf, offset, sr = FEATURE_SR) {
  const d = cmndf(buf, offset, sr);
  const tauMin = Math.floor(sr / MAX_F0), tauMax = d.length - 1;
  let tau = -1;
  for (let t = tauMin; t <= tauMax; t++) {
    if (d[t] < YIN_THRESHOLD) {
      while (t + 1 <= tauMax && d[t + 1] < d[t]) t++;
      tau = t;
      break;
    }
  }
  return tau < 0 ? 0 : sr / refineTau(d, tau);
}

const CAND_THRESHOLD = 0.4;
const NOT_PICK_COST = 0.25;
const IMPLIED_COST = 0.4;
const MIN_MIDI = 69 + 12 * Math.log2(MIN_F0 / 440), MAX_MIDI = 69 + 12 * Math.log2(MAX_F0 / 440);
/**
 * All plausible pitches in a frame: every CMNDF dip below CAND_THRESHOLD, as
 * [{ midi, cost }] where cost is the dip depth (0 = perfectly periodic). YIN's octave errors are
 * a second dip winning on one frame, so keeping the alternatives lets the tracker pick a smooth path.
 */
export function yinCandidates(buf, offset, sr = FEATURE_SR) {
  const d = cmndf(buf, offset, sr);
  const tauMin = Math.floor(sr / MAX_F0), tauMax = d.length - 1;
  const out = [];
  let pick = -1; // YIN's own choice: the first dip under the threshold
  for (let t = Math.max(2, tauMin); t < tauMax; t++) {
    if (d[t] < CAND_THRESHOLD && d[t] <= d[t - 1] && d[t] < d[t + 1]) {
      if (pick < 0 && d[t] < YIN_THRESHOLD) pick = out.length;
      out.push({ midi: hzToMidi(sr / refineTau(d, t)), cost: d[t] });
    }
  }
  // Multiples of the period dip almost as deep as the period itself, so depth alone can't tell an
  // octave apart. YIN's first-dip rule usually can; keep it as the default and make every other
  // candidate cost extra, so only continuity with the neighbouring frames can overrule it.
  out.forEach((c, k) => { if (k !== pick) c.cost += NOT_PICK_COST; });
  // When the period itself is masked (vocal fry, a harmony or instrument bleeding in), the frame
  // may not even have a dip at the true pitch. Offer an octave either side of each dip as an
  // implied candidate, so continuity can carry the line through a short masked stretch.
  const real = out.slice();
  for (const c of real) for (const k of [12, -12]) {
    const m = c.midi + k;
    if (m < MIN_MIDI || m > MAX_MIDI || real.some((r) => Math.abs(r.midi - m) < 0.5)) continue;
    out.push({ midi: m, cost: c.cost + IMPLIED_COST });
  }
  return out;
}

export const hzToMidi = (hz) => 69 + 12 * Math.log2(hz / 440);

/**
 * Extract per-frame features from mono audio.
 * Returns { midi: Float32Array (NaN = unvoiced), db: Float32Array, n }.
 */
export function extractFeatures(samples, srcRate, onProgress) {
  const x = resample(samples, srcRate);
  const n = Math.max(0, Math.floor((x.length - WIN) / HOP) + 1);
  const midi = new Float32Array(n).fill(NaN);
  const db = new Float32Array(n);
  const cands = new Array(n);
  for (let i = 0; i < n; i++) {
    const off = i * HOP;
    let e = 0;
    for (let j = 0; j < WIN; j++) e += x[off + j] * x[off + j];
    const rmsDb = 10 * Math.log10(e / WIN + 1e-12);
    db[i] = rmsDb;
    if (onProgress && i % 500 === 0) onProgress(i / n);
    if (rmsDb < SILENCE_DB) { cands[i] = null; continue; }
    const c = yinCandidates(x, off);
    // Voiced when some dip passes YIN's usual threshold (same voicing rule as before)
    cands[i] = c.some((k) => k.cost < YIN_THRESHOLD) ? c : null;
  }
  trackPitch(cands, midi);
  cleanContour(midi);
  return { midi, db, n };
}

// How fast a voice can move. Singers glide or leap at up to roughly 50-100 semitones per second
// (an octave leap takes ~100-200 ms; very fast, trained runs approach the top of that range), so
// within one 20 ms frame anything beyond ~2 semitones is suspicious, and a full octave in one
// frame (600 st/s) is not something a larynx does: that's the tracker grabbing the wrong dip.
export const MAX_SLEW_ST_PER_SEC = 100;
const SLEW_FREE = MAX_SLEW_ST_PER_SEC * HOP_SEC; // 2 st per frame without penalty
const SLEW_COST = 0.12; // per semitone beyond that, in dip-depth units (a 1-frame octave jump ~1.2)
const MAX_GAP = 10; // unvoiced frames bridged by one path (200 ms)

/**
 * Choose one candidate per voiced frame by Viterbi: cost = dip depth + a penalty for moving faster
 * than a voice can. A real leap is still allowed (paid once), but a one-frame octave spike that
 * comes straight back pays twice and loses to the smooth path. Writes midi in place.
 */
export function trackPitch(cands, midi) {
  const n = cands.length;
  let i = 0;
  while (i < n) {
    if (!cands[i] || !cands[i].length) { i++; continue; }
    // A segment: voiced frames with gaps of at most MAX_GAP
    const frames = [];
    let j = i, gap = 0;
    while (j < n && gap <= MAX_GAP) {
      if (cands[j] && cands[j].length) { frames.push(j); gap = 0; } else gap++;
      j++;
    }
    const cost = [Float64Array.from(cands[frames[0]], (c) => c.cost)];
    const back = [null];
    for (let f = 1; f < frames.length; f++) {
      const prev = cands[frames[f - 1]], cur = cands[frames[f]];
      const free = SLEW_FREE * (frames[f] - frames[f - 1]);
      const pc = cost[f - 1];
      const cc = new Float64Array(cur.length), bb = new Int32Array(cur.length);
      for (let a = 0; a < cur.length; a++) {
        let best = Infinity, arg = 0;
        for (let b = 0; b < prev.length; b++) {
          const jump = Math.abs(cur[a].midi - prev[b].midi);
          const v = pc[b] + SLEW_COST * Math.max(0, jump - free);
          if (v < best) { best = v; arg = b; }
        }
        cc[a] = best + cur[a].cost; bb[a] = arg;
      }
      cost.push(cc); back.push(bb);
    }
    let k = 0;
    const last = cost[cost.length - 1];
    for (let a = 1; a < last.length; a++) if (last[a] < last[k]) k = a;
    for (let f = frames.length - 1; f >= 0; f--) {
      midi[frames[f]] = cands[frames[f]][k].midi;
      if (f > 0) k = back[f][k];
    }
    i = j;
  }
  return midi;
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
  // Free end: best cell on the last reference row. If the take stopped early (the band never
  // reaches the last row), end on the last reference row the take reaches instead.
  let i = N - 1, bestK = -1, bestV = INF;
  for (; i >= 0 && bestK < 0; i--) {
    for (let k = 0; k < W; k++) if (D[i * W + k] < bestV) { bestV = D[i * W + k]; bestK = k; }
  }
  i++;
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
  const alignedDb = new Float32Array(ref.n).fill(NaN); // your loudness at each reference frame
  const alignedVoiced = new Uint8Array(ref.n); // 1 where you were singing (pitch detected)
  const centsErr = new Float32Array(ref.n).fill(NaN);
  const credit = new Float32Array(ref.n).fill(NaN);
  const offsetMs = new Float32Array(ref.n).fill(NaN);
  const refSm = smooth(ref.db, 5), userSm = smooth(user.db, 5);

  for (let i = 0; i < ref.n; i++) {
    const j = match[i];
    if (j < 0) continue;
    offsetMs[i] = (j - i - lag) * HOP_SEC * 1000; // + = late (dragging), - = early (rushing)
    alignedDb[i] = userSm[j];
    alignedVoiced[i] = Number.isNaN(user.midi[j]) ? 0 : 1;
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
    phrases, alignedMidi, offsetMs, alignedDb, alignedVoiced, refDb: refSm, match,
  };
}
