// Usage: node tools/contour.mjs <mono float32le raw file> <sampleRate>
// Prints {hopSec, midi[], db[]} JSON using the exact same pitch tracker the app uses.
import fs from 'fs';
import { extractFeatures, HOP_SEC } from '../dsp.js';

const [file, rate] = process.argv.slice(2);
const buf = fs.readFileSync(file);
const samples = new Float32Array(buf.buffer, buf.byteOffset, buf.length / 4);
const f = extractFeatures(samples, Number(rate));
const round = (v, d) => (Number.isNaN(v) ? null : Math.round(v * 10 ** d) / 10 ** d);
process.stdout.write(JSON.stringify({
  hopSec: HOP_SEC,
  midi: Array.from(f.midi, (v) => round(v, 2)),
  db: Array.from(f.db, (v) => round(v, 1)),
}));
