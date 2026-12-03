// Octave spikes vs real leaps: the pitch tracker should drop one-frame octave errors (which no
// voice can produce) but keep a real octave leap that is held.
//   node tests/pitchtrack.test.mjs
import { extractFeatures, yinFrame, hzToMidi, resample, HOP, WIN, HOP_SEC } from '../dsp.js';

const SR = 16000;
const notes = [ // [midi, seconds]
  [57, 0.6], [60, 0.5], [64, 0.5], [76, 0.6], [64, 0.4], [62, 0.6], [69, 0.5], [57, 0.8],
];
// "Bursts" of period doubling (vocal fry / a harmony leaking in) that fool YIN into octave errors
// (mid-note; a burst right before a real octave drop is genuinely ambiguous, so none sits there)
const bursts = [0.25, 0.85, 1.35, 1.85, 2.75, 3.3, 3.95];
const n = Math.round(notes.reduce((s, [, d]) => s + d, 0) * SR) + SR / 2;
const x = new Float32Array(n);
const truth = [];
let t = 0, ph = 0;
for (const [m, d] of notes) {
  const f = 440 * 2 ** ((m - 69) / 12);
  const n0 = Math.round(t * SR), n1 = Math.round((t + d) * SR);
  for (let i = n0; i < n1; i++) {
    const tt = i / SR;
    ph += (2 * Math.PI * f * (1 + 0.004 * Math.sin(2 * Math.PI * 5.5 * tt))) / SR;
    const burst = bursts.some((b) => tt >= b && tt < b + 0.05);
    let v = Math.sin(ph) + 0.5 * Math.sin(2 * ph) + 0.3 * Math.sin(3 * ph);
    if (burst) v += 1.4 * Math.sin(ph / 2) + 0.7 * Math.sin(1.5 * ph);
    x[i] = 0.3 * v * Math.min(1, (i - n0) / 400, (n1 - i) / 400);
  }
  truth.push([t, t + d, m]);
  t += d;
}
const truthAt = (sec) => { for (const [a, b, m] of truth) if (sec >= a + 0.06 && sec < b - 0.06) return m; return NaN; };

function count(midi) {
  let bad = 0, total = 0;
  for (let i = 0; i < midi.length; i++) {
    const m = truthAt(i * HOP_SEC + WIN / 2 / SR);
    if (Number.isNaN(m) || Number.isNaN(midi[i])) continue;
    total++;
    if (Math.abs(midi[i] - m) > 6) bad++;
  }
  return { bad, total };
}

// Old behaviour: YIN's first dip per frame, no tracking
const xs = resample(x, SR);
const old = new Float32Array(Math.floor((xs.length - WIN) / HOP) + 1);
for (let i = 0; i < old.length; i++) { const f = yinFrame(xs, i * HOP); old[i] = f > 0 ? hzToMidi(f) : NaN; }
const before = count(old);
const after = count(extractFeatures(x, SR).midi);
console.log(`octave-wrong frames: per-frame YIN ${before.bad}/${before.total}, tracked ${after.bad}/${after.total}`);
// The held leap up to 76 (an octave above 64) must survive
const f = extractFeatures(x, SR).midi;
let leap = 0, leapN = 0;
for (let i = 0; i < f.length; i++) { const s = i * HOP_SEC + WIN / 2 / SR; if (truthAt(s) === 76) { leapN++; if (Math.abs(f[i] - 76) < 1) leap++; } }
console.log(`held octave leap kept on ${leap}/${leapN} frames`);
const ok = after.bad <= 1 && before.bad > after.bad && leap >= 0.9 * leapN;
console.log(ok ? 'PASS' : 'FAIL');
process.exit(ok ? 0 : 1);
