import { resample, yinFrame, hzToMidi, scoreTake, HOP_SEC, WIN } from './dsp.js';

const $ = (id) => document.getElementById(id);
const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
const noteName = (m) => NOTE_NAMES[((Math.round(m) % 12) + 12) % 12] + (Math.floor(Math.round(m) / 12) - 1);

const state = {
  ctx: null, backing: null, vocal: null, ref: null, refRange: [55, 75],
  take: null, takeRate: 0, result: null, recording: null,
};

// ---------- Audio context + worker helpers ----------
function audioCtx() {
  if (!state.ctx) state.ctx = new AudioContext({ latencyHint: 'interactive' });
  return state.ctx;
}

const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
let jobId = 0;
function analyze(samples, sampleRate, onProgress) {
  const id = ++jobId;
  return new Promise((resolve) => {
    const handler = (e) => {
      if (e.data.id !== id) return;
      if (e.data.progress != null && onProgress) onProgress(e.data.progress);
      if (e.data.done) { worker.removeEventListener('message', handler); resolve(e.data.features); }
    };
    worker.addEventListener('message', handler);
    worker.postMessage({ id, samples, sampleRate });
  });
}

function mono(buf) {
  const out = new Float32Array(buf.length);
  for (let c = 0; c < buf.numberOfChannels; c++) {
    const d = buf.getChannelData(c);
    for (let i = 0; i < d.length; i++) out[i] += d[i] / buf.numberOfChannels;
  }
  return out;
}

// ---------- Song loading ----------
function setStatus(msg) { $('songStatus').textContent = msg; }

async function loadFile(input) {
  const file = input.files[0];
  if (!file) return null;
  return audioCtx().decodeAudioData(await file.arrayBuffer());
}

async function prepareReference() {
  if (!state.vocal) { setStatus(state.backing ? 'Backing loaded. Now add the reference vocal.' : ''); return; }
  setStatus('Analyzing reference vocal…');
  $('recBtn').disabled = true;
  state.ref = await analyze(mono(state.vocal), state.vocal.sampleRate,
    (p) => setStatus(`Analyzing reference vocal… ${Math.round(p * 100)}%`));
  const voiced = Array.from(state.ref.midi).filter((m) => !Number.isNaN(m)).sort((a, b) => a - b);
  if (voiced.length < 10) { setStatus('Could not find a clear vocal in that file. Try a cleaner acapella.'); return; }
  state.refRange = [voiced[Math.floor(voiced.length * 0.02)] - 3, voiced[Math.floor(voiced.length * 0.98)] + 3];
  const dur = Math.max(state.vocal.duration, state.backing?.duration || 0);
  setStatus(`Ready: ${fmt(dur)} song, vocal range ${noteName(voiced[Math.floor(voiced.length * 0.02)])} to ${noteName(voiced[Math.floor(voiced.length * 0.98)])}.` +
    (state.backing ? '' : ' (No backing track, so only the guide vocal will play.)'));
  $('recBtn').disabled = false;
  drawLive(0, []);
}

$('backingFile').addEventListener('change', async (e) => {
  try { state.backing = await loadFile(e.target); prepareReference(); }
  catch { setStatus('Could not decode the backing track.'); }
});
$('vocalFile').addEventListener('change', async (e) => {
  try { state.vocal = await loadFile(e.target); prepareReference(); }
  catch { setStatus('Could not decode the vocal file.'); }
});
$('demoBtn').addEventListener('click', () => {
  const { vocal, backing } = makeDemoSong(audioCtx());
  state.vocal = vocal; state.backing = backing;
  $('guideVol').value = 0.4;
  prepareReference();
});

// ---------- Mode ----------
const mode = () => document.querySelector('input[name=mode]:checked').value;
document.querySelectorAll('input[name=mode]').forEach((r) => r.addEventListener('change', () => {
  $('modeHint').textContent = mode() === 'headphones'
    ? 'With headphones the mic only hears you, so scores are most accurate. The guide vocal plays in your ears only.'
    : 'The browser tries to cancel the music from the mic. Keep speakers low and close to the screen, and turn the guide vocal down or off, because any leftover vocal gets scored as you.';
  if (mode() === 'speakers') $('guideVol').value = 0;
}));

// ---------- Recording ----------
const RECORDER_WORKLET = `
class Rec extends AudioWorkletProcessor {
  constructor() { super(); this.start = Infinity; this.on = true;
    this.port.onmessage = (e) => { if (e.data.start != null) this.start = e.data.start; if (e.data.stop) this.on = false; }; }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch && this.on && currentFrame + ch.length > this.start) {
      this.port.postMessage(ch.slice(Math.max(0, this.start - currentFrame)));
    }
    return this.on;
  }
}
registerProcessor('rec', Rec);`;
let workletReady = null;

async function startRecording() {
  const ctx = audioCtx();
  await ctx.resume();
  const headphones = mode() === 'headphones';
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: !headphones, noiseSuppression: !headphones, autoGainControl: false, channelCount: 1 },
    });
  } catch (err) {
    alertMsg('Microphone access was blocked. Allow it in your browser and try again.');
    return;
  }
  if (!workletReady) {
    const url = URL.createObjectURL(new Blob([RECORDER_WORKLET], { type: 'application/javascript' }));
    workletReady = ctx.audioWorklet.addModule(url);
  }
  await workletReady;

  const mic = ctx.createMediaStreamSource(stream);
  const rec = new AudioWorkletNode(ctx, 'rec', { numberOfInputs: 1, numberOfOutputs: 1, channelCount: 1 });
  const sink = ctx.createGain(); sink.gain.value = 0; // keeps the worklet pulled without echoing the mic
  const analyser = ctx.createAnalyser(); analyser.fftSize = 4096;
  mic.connect(rec).connect(sink).connect(ctx.destination);
  mic.connect(analyser);

  const chunks = [];
  rec.port.onmessage = (e) => chunks.push(e.data);

  const sources = [];
  const play = (buf, vol) => {
    if (!buf) return;
    const s = ctx.createBufferSource(); s.buffer = buf;
    const g = ctx.createGain(); g.gain.value = vol;
    s.connect(g).connect(ctx.destination);
    sources.push({ s, g });
    return s;
  };
  const backingSrc = play(state.backing, +$('backingVol').value);
  const guideSrc = play(state.vocal, +$('guideVol').value);
  const startAt = ctx.currentTime + 0.3;
  sources.forEach(({ s }) => s.start(startAt));
  // Account for output + input buffering so the take lines up with what you heard.
  const latency = (ctx.outputLatency || 0) + (ctx.baseLatency || 0);
  rec.port.postMessage({ start: Math.round((startAt + latency) * ctx.sampleRate) });

  const duration = Math.max(state.vocal.duration, state.backing?.duration || 0);
  const trail = [];
  const r = { ctx, stream, rec, sources, chunks, startAt, duration, analyser, trail, raf: 0, backingSrc, guideSrc };
  state.recording = r;
  $('recBtn').disabled = true; $('stopBtn').disabled = false;
  $('results').classList.add('hidden');

  const tbuf = new Float32Array(analyser.fftSize);
  const tick = () => {
    const t = ctx.currentTime - startAt;
    analyser.getFloatTimeDomainData(tbuf);
    const x = resample(tbuf, ctx.sampleRate);
    let e = 0; for (let i = 0; i < WIN && i < x.length; i++) e += x[i] * x[i];
    const db = 10 * Math.log10(e / WIN + 1e-12);
    let m = NaN;
    if (db > -50 && x.length >= WIN) { const f = yinFrame(x, 0); if (f > 0) m = hzToMidi(f); }
    if (t >= 0) trail.push([t, m]);
    $('liveNote').textContent = Number.isNaN(m) ? '' : noteName(m);
    $('clock').textContent = `${fmt(Math.max(0, t))} / ${fmt(duration)}`;
    drawLive(t, trail);
    if (t >= duration + 0.5) { stopRecording(); return; }
    r.raf = requestAnimationFrame(tick);
  };
  r.raf = requestAnimationFrame(tick);
}

async function stopRecording() {
  const r = state.recording;
  if (!r) return;
  state.recording = null;
  cancelAnimationFrame(r.raf);
  r.rec.port.postMessage({ stop: true });
  r.sources.forEach(({ s }) => { try { s.stop(); } catch {} });
  r.stream.getTracks().forEach((t) => t.stop());
  $('stopBtn').disabled = true;
  $('liveNote').textContent = 'Scoring…';
  await new Promise((res) => setTimeout(res, 150)); // let the last chunks arrive
  const len = r.chunks.reduce((s, c) => s + c.length, 0);
  const take = new Float32Array(len);
  let o = 0; for (const c of r.chunks) { take.set(c, o); o += c.length; }
  state.take = take; state.takeRate = r.ctx.sampleRate;
  if (len < r.ctx.sampleRate) { $('liveNote').textContent = 'Take too short to score.'; $('recBtn').disabled = false; return; }
  const user = await analyze(take, r.ctx.sampleRate);
  state.result = scoreTake(state.ref, user);
  $('liveNote').textContent = '';
  $('recBtn').disabled = false;
  showResults(state.result);
}

$('recBtn').addEventListener('click', startRecording);
$('stopBtn').addEventListener('click', stopRecording);

function alertMsg(msg) { $('liveNote').textContent = msg; }

// ---------- Drawing ----------
function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

function setupCanvas(c) {
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = c.clientHeight || +c.getAttribute('height');
  if (c.width !== Math.round(w * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
  const g = c.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  return { g, w, h };
}

function drawPitchAxis(g, w, h, lo, hi) {
  g.strokeStyle = cssVar('--line'); g.fillStyle = cssVar('--muted'); g.lineWidth = 1;
  g.font = '11px system-ui';
  for (let m = Math.ceil(lo); m <= hi; m++) {
    if (((m % 12) + 12) % 12 !== 0 && ((m % 12) + 12) % 12 !== 7) continue; // label C and G lines
    const y = h - ((m - lo) / (hi - lo)) * h;
    g.beginPath(); g.moveTo(0, y); g.lineTo(w, y); g.stroke();
    g.fillText(noteName(m), 4, y - 3);
  }
}

function drawLive(t, trail) {
  const c = $('live');
  const { g, w, h } = setupCanvas(c);
  if (!state.ref) {
    g.fillStyle = cssVar('--muted'); g.font = '14px system-ui';
    g.fillText('Load a song to see the melody here.', 16, h / 2);
    return;
  }
  const [lo, hi] = state.refRange;
  const span = 8, t0 = t - span * 0.35;
  const X = (tt) => ((tt - t0) / span) * w;
  const Y = (m) => h - ((m - lo) / (hi - lo)) * h;
  drawPitchAxis(g, w, h, lo, hi);
  // Reference melody as rounded bars
  g.strokeStyle = cssVar('--ref'); g.lineWidth = 8; g.lineCap = 'round';
  const i0 = Math.max(0, Math.floor(t0 / HOP_SEC)), i1 = Math.min(state.ref.n, Math.ceil((t0 + span) / HOP_SEC));
  g.beginPath();
  let pen = false;
  for (let i = i0; i < i1; i++) {
    const m = state.ref.midi[i];
    if (Number.isNaN(m)) { pen = false; continue; }
    const x = X(i * HOP_SEC), y = Y(m);
    if (pen) g.lineTo(x, y); else g.moveTo(x, y);
    pen = true;
  }
  g.globalAlpha = 0.6; g.stroke(); g.globalAlpha = 1;
  // Your live pitch (octave-shifted toward the reference so low/high voices both line up)
  g.fillStyle = cssVar('--you');
  for (let k = trail.length - 1; k >= 0; k--) {
    const [tt, m] = trail[k];
    if (tt < t0) break;
    if (Number.isNaN(m)) continue;
    const ri = Math.min(state.ref.n - 1, Math.max(0, Math.round(tt / HOP_SEC)));
    let mm = m;
    const target = Number.isNaN(state.ref.midi[ri]) ? (lo + hi) / 2 : state.ref.midi[ri];
    while (mm - target > 6) mm -= 12;
    while (target - mm > 6) mm += 12;
    g.beginPath(); g.arc(X(tt), Y(mm), 3, 0, Math.PI * 2); g.fill();
  }
  // Now line
  g.strokeStyle = cssVar('--accent'); g.lineWidth = 2;
  g.beginPath(); g.moveTo(X(t), 0); g.lineTo(X(t), h); g.stroke();
}

function drawResultPlot(res) {
  const c = $('pitchPlot');
  const { g, w, h } = setupCanvas(c);
  const [lo, hi] = state.refRange;
  const n = state.ref.n, dur = n * HOP_SEC;
  const X = (i) => (i * HOP_SEC / dur) * w;
  const Y = (m) => h - ((m - lo) / (hi - lo)) * h;
  drawPitchAxis(g, w, h, lo, hi);
  const line = (arr, color, width) => {
    g.strokeStyle = color; g.lineWidth = width; g.lineCap = 'round'; g.beginPath();
    let pen = false;
    for (let i = 0; i < n; i++) {
      const m = arr[i];
      if (Number.isNaN(m)) { pen = false; continue; }
      if (pen) g.lineTo(X(i), Y(m)); else g.moveTo(X(i), Y(m));
      pen = true;
    }
    g.stroke();
  };
  line(state.ref.midi, cssVar('--ref'), 4);
  line(res.alignedMidi, cssVar('--you'), 1.5);
}

function showResults(res) {
  $('results').classList.remove('hidden');
  $('overall').textContent = res.overall;
  for (const [k, bar, val] of [['pitch', 'pitchBar', 'pitchVal'], ['timing', 'timingBar', 'timingVal'], ['loudness', 'loudBar', 'loudVal']]) {
    $(bar).style.width = res[k] + '%'; $(val).textContent = res[k];
  }
  $('resultMeta').textContent = `Detected latency ${res.latencyMs} ms (ignored for scoring). Average timing drift ${res.meanAbsOffsetMs} ms. Weights: pitch 50%, timing 30%, loudness 20%.`;
  drawResultPlot(res);
  const tb = $('phraseTable').querySelector('tbody');
  tb.innerHTML = '';
  for (const p of res.phrases) {
    const tr = document.createElement('tr');
    const tags = p.tags.length ? p.tags.map((t) => `<span>${t}</span>`).join('') : '<span class="ok">on point</span>';
    const timing = Math.abs(p.timingMs) < 40 ? 'on time' : p.timingMs > 0 ? `${p.timingMs} ms late` : `${-p.timingMs} ms early`;
    tr.innerHTML = `<td>${fmt(p.startSec)}</td><td>${p.pitch}</td><td>${p.biasCents > 0 ? '+' : ''}${p.biasCents}¢</td><td>${timing}</td><td class="tags">${tags}</td>`;
    tb.appendChild(tr);
  }
  $('results').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// ---------- Playback / export ----------
function takeBuffer() {
  const ctx = audioCtx();
  const b = ctx.createBuffer(1, state.take.length, state.takeRate);
  b.copyToChannel(state.take, 0);
  return b;
}
let playing = [];
function stopPlayback() { playing.forEach((s) => { try { s.stop(); } catch {} }); playing = []; }
function playBuf(buf, when, vol = 1) {
  const ctx = audioCtx();
  const s = ctx.createBufferSource(); s.buffer = buf;
  const g = ctx.createGain(); g.gain.value = vol;
  s.connect(g).connect(ctx.destination); s.start(when); playing.push(s);
}
$('playTake').addEventListener('click', async () => {
  stopPlayback(); await audioCtx().resume(); playBuf(takeBuffer(), 0);
});
$('playMix').addEventListener('click', async () => {
  stopPlayback(); const ctx = audioCtx(); await ctx.resume();
  const t = ctx.currentTime + 0.1, lag = (state.result?.latencyMs || 0) / 1000;
  if (state.backing) playBuf(state.backing, t + lag, 0.6);
  playBuf(takeBuffer(), t);
});
$('downloadTake').addEventListener('click', () => {
  const blob = encodeWav(state.take, state.takeRate);
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = 'my-take.wav'; a.click();
});

function encodeWav(samples, rate) {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const v = new DataView(buf);
  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, 'RIFF'); v.setUint32(4, 36 + samples.length * 2, true); str(8, 'WAVE'); str(12, 'fmt ');
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  str(36, 'data'); v.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, samples[i])) * 0x7fff, true);
  return new Blob([buf], { type: 'audio/wav' });
}

// ---------- Demo song (an original 8-bar melody, synthesized) ----------
function makeDemoSong(ctx) {
  const sr = ctx.sampleRate, beat = 0.6;
  const melody = [
    [null, 4],
    [60, 1], [64, 1], [67, 1.5], [null, 0.5], [69, 1], [67, 1], [64, 1.5], [null, 0.5],
    [65, 1], [64, 1], [62, 1], [60, 1], [62, 3], [null, 1],
    [60, 1], [64, 1], [67, 1.5], [null, 0.5], [69, 1], [71, 1], [72, 1.5], [null, 0.5],
    [71, 1], [69, 1], [67, 1], [65, 1], [64, 1], [62, 1], [60, 2], [null, 2],
  ];
  const chords = [[48, 52, 55], [45, 48, 52], [41, 45, 48], [43, 47, 50], [48, 52, 55], [41, 45, 48], [43, 47, 50], [48, 52, 55]];
  const beats = melody.reduce((s, [, b]) => s + b, 0);
  const len = Math.ceil(beats * beat * sr);
  const vocal = ctx.createBuffer(1, len, sr), backing = ctx.createBuffer(1, len, sr);
  const v = vocal.getChannelData(0), b = backing.getChannelData(0);
  const hz = (m) => 440 * 2 ** ((m - 69) / 12);
  // Vocal-like tone: a few harmonics, gentle vibrato, soft attack/release
  let t = 0, ph = 0;
  for (const [m, nb] of melody) {
    const n0 = Math.floor(t * sr), n1 = Math.floor((t + nb * beat) * sr);
    if (m !== null) for (let n = n0; n < n1; n++) {
      const tt = (n - n0) / sr;
      const env = Math.min(1, tt / 0.04, (n1 - n) / sr / 0.08) * (0.85 + 0.15 * Math.sin(Math.PI * Math.min(1, tt / (nb * beat))));
      ph += (2 * Math.PI * hz(m) * (1 + 0.005 * Math.sin(2 * Math.PI * 5.5 * tt) * Math.min(1, tt / 0.3))) / sr;
      v[n] = 0.5 * env * (Math.sin(ph) + 0.4 * Math.sin(2 * ph) + 0.2 * Math.sin(3 * ph) + 0.08 * Math.sin(4 * ph)) / 1.7;
    }
    t += nb * beat;
  }
  // Backing: count-in clicks, pad chords, bass, hats
  const barSec = 4 * beat, offset = 4 * beat;
  for (let n = 0; n < len; n++) {
    const tt = n / sr;
    const beatPos = (tt / beat) % 1, beatIdx = Math.floor(tt / beat);
    if (tt < offset) { // count-in
      b[n] = beatPos * beat < 0.03 ? 0.4 * Math.sin(2 * Math.PI * (beatIdx === 0 ? 1600 : 1000) * tt) * (1 - beatPos * beat / 0.03) : 0;
      continue;
    }
    const bar = Math.floor((tt - offset) / barSec);
    if (bar >= chords.length) { b[n] = 0; continue; }
    const ch = chords[bar];
    const barPos = ((tt - offset) % barSec) / barSec;
    const padEnv = Math.min(1, barPos * barSec / 0.1) * (1 - 0.3 * barPos);
    let s = 0;
    for (const m of ch) s += Math.sin(2 * Math.PI * hz(m + 12) * tt) * 0.06;
    s *= padEnv;
    const bassEnv = Math.exp(-beatPos * 3);
    s += 0.18 * bassEnv * Math.sin(2 * Math.PI * hz(ch[0] - 12) * tt);
    const hat = ((tt / (beat / 2)) % 1) * (beat / 2);
    if (hat < 0.02) s += 0.03 * (Math.random() * 2 - 1) * (1 - hat / 0.02);
    b[n] = s;
  }
  return { vocal, backing };
}

function fmt(sec) { const s = Math.max(0, Math.round(sec)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`; }

drawLive(0, []);
window.addEventListener('resize', () => { if (!state.recording) drawLive(0, []); if (state.result) drawResultPlot(state.result); });
