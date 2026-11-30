// Runs pitch/loudness extraction off the main thread.
import { extractFeatures } from './dsp.js';

self.onmessage = (e) => {
  const { id, samples, sampleRate } = e.data;
  const f = extractFeatures(samples, sampleRate, (p) => self.postMessage({ id, progress: p }));
  self.postMessage({ id, done: true, features: f }, [f.midi.buffer, f.db.buffer]);
};
