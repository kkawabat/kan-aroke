// Octave-slip correction: short octave blips are fixed, real octave leaps are kept.
import { fixOctaveJumps, makeOctaveStabilizer, extractFeatures, hzToMidi } from '../dsp.js';
let failed = 0;
const check = (name, ok) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}`); if (!ok) failed++; };
const arr = (...parts) => Float32Array.from(parts.flat());
const fill = (v, n) => new Array(n).fill(v);

// 1. A 3-frame octave-up blip inside a held note is folded back
let m = arr(fill(60, 20), fill(72.1, 3), fill(60.2, 20));
fixOctaveJumps(m);
check('short blip up is corrected', Math.abs(m[21] - 60.1) < 0.01);
// 2. Octave-down blip at the start of a note (subharmonic)
m = arr(fill(64, 15), [NaN], fill(52, 4), fill(64, 15));
fixOctaveJumps(m);
check('short blip down after a gap is corrected', Math.abs(m[17] - 64) < 0.01);
// 3. A real octave leap (held 0.5 s) stays
m = arr(fill(60, 20), fill(72, 25), fill(60, 20));
fixOctaveJumps(m);
check('real octave leap is kept', m[30] === 72);
// 4. A short but non-octave note (a 5th) stays
m = arr(fill(60, 20), fill(67, 4), fill(60, 20));
fixOctaveJumps(m);
check('short non-octave note is kept', m[21] === 67);

// 5. Live stabilizer: blip held, sustained leap accepted after the hold time
const stab = makeOctaveStabilizer(0.16);
const out = [];
for (let f = 0; f < 60; f++) {
  const t = f / 60;
  const raw = f >= 20 && f < 23 ? 72 : f >= 35 ? 72 : 60; // blip at 20-22, real leap from 35
  out.push(stab(t, raw));
}
check('live blip is held in the octave', out[21] === 60);
check('live leap appears after the hold', out[50] === 72);

// 6. End to end: a voice whose fundamental is weak (prone to octave-up errors)
const SR = 16000, dur = 3, f0 = 140;
const x = new Float32Array(SR * dur);
let ph = 0;
for (let i = 0; i < x.length; i++) {
  const t = i / SR;
  ph += 2 * Math.PI * f0 * (1 + 0.004 * Math.sin(2 * Math.PI * 5 * t)) / SR; // gentle vibrato
  // fundamental fades in and out, letting the 2nd harmonic dominate at times
  const a1 = 0.12 + 0.12 * Math.sin(2 * Math.PI * 0.7 * t);
  x[i] = a1 * Math.sin(ph) + 0.8 * Math.sin(2 * ph) + 0.3 * Math.sin(3 * ph) + 0.01 * (Math.random() * 2 - 1);
}
const f = extractFeatures(x, SR);
const target = hzToMidi(f0);
let voiced = 0, off = 0;
for (const v of f.midi) if (!Number.isNaN(v)) { voiced++; if (Math.abs(v - target) > 1) off++; }
console.log(`     weak-fundamental voice: ${off}/${voiced} frames away from the true pitch`);
check('weak-fundamental voice has no octave slips left', voiced > 100 && off / voiced < 0.02);

if (failed) { console.log(`${failed} failed`); process.exit(1); }
