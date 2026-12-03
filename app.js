import { resample, yinFrame, hzToMidi, scoreTake, HOP_SEC, WIN } from './dsp.js';

const $ = (id) => document.getElementById(id);
const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
const noteName = (m) => NOTE_NAMES[((Math.round(m) % 12) + 12) % 12] + (Math.floor(Math.round(m) / 12) - 1);

const state = {
  ctx: null, backing: null, vocal: null, ref: null, refRange: [55, 75],
  take: null, takeRate: 0, result: null, recording: null,
  source: 'youtube', player: null, playerId: null, origPlayer: null, origPlayerId: null,
  ytRef: null, ytRefDur: 0, ytLabel: '', songList: [], presets: [], sync: null, syncMap: null, packStart: 0,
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

/** Install a reference contour ({midi, db, n}) and report it. */
function setReference(ref, durationSec, extra = '') {
  const voiced = Array.from(ref.midi).filter((m) => !Number.isNaN(m)).sort((a, b) => a - b);
  if (voiced.length < 10) { setStatus('Could not find a clear vocal in that reference. Try a cleaner acapella.'); return false; }
  const lo = voiced[Math.floor(voiced.length * 0.02)], hi = voiced[Math.floor(voiced.length * 0.98)];
  state.ref = ref;
  state.refRange = [lo - 3, hi + 3];
  setStatus(`Ready: ${fmt(durationSec)} of vocal, range ${noteName(lo)} to ${noteName(hi)}.${extra}`);
  $('recBtn').disabled = false;
  drawLive(0, []);
  return true;
}

async function analyzeVocal(buf) {
  setStatus('Analyzing reference vocal…');
  $('recBtn').disabled = true;
  return analyze(mono(buf), buf.sampleRate, (p) => setStatus(`Analyzing reference vocal… ${Math.round(p * 100)}%`));
}

async function prepareReference() {
  if (!state.vocal) { setStatus(state.backing ? 'Backing loaded. Now add the reference vocal.' : ''); return; }
  const ref = await analyzeVocal(state.vocal);
  setReference(ref, Math.max(state.vocal.duration, state.backing?.duration || 0),
    state.backing ? '' : ' No backing track, so only the guide vocal will play.');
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
  setSource('files');
  const { vocal, backing } = makeDemoSong(audioCtx());
  state.vocal = vocal; state.backing = backing;
  $('guideVol').value = 0.4;
  prepareReference();
});

// ---------- Source tabs ----------
function setSource(src) {
  state.source = src;
  document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t.dataset.src === src));
  $('pane-youtube').classList.toggle('hidden', src !== 'youtube');
  $('pane-files').classList.toggle('hidden', src !== 'files');
  $('ytWrap').classList.toggle('hidden', src !== 'youtube' || !state.player);
  if (src !== 'youtube') stopSync();
  $('guideCtl').classList.toggle('hidden', src === 'youtube');
  $('backingCtl').classList.toggle('hidden', src === 'youtube');
  state.ref = null; $('recBtn').disabled = true; setStatus(''); drawLive(0, []);
  if (src === 'youtube') maybeReadyYouTube();
}
document.querySelectorAll('.tab').forEach((t) => t.addEventListener('click', () => setSource(t.dataset.src)));

// ---------- YouTube ----------
const parseYouTubeId = (s) => {
  s = String(s || '').trim();
  const m = s.match(/(?:v=|youtu\.be\/|shorts\/|embed\/|live\/)([A-Za-z0-9_-]{11})/);
  return m ? m[1] : (/^[A-Za-z0-9_-]{11}$/.test(s) ? s : null);
};
let ytApi = null;
function loadYouTubeApi() {
  if (!ytApi) ytApi = new Promise((res) => {
    window.onYouTubeIframeAPIReady = res;
    const s = document.createElement('script');
    s.src = 'https://www.youtube.com/iframe_api';
    document.head.appendChild(s);
  });
  return ytApi;
}
/** Create or retarget an embedded player; key is 'player' (karaoke, main) or 'origPlayer'. */
async function setPlayerVideo(key, elId, wrapId, id) {
  const idKey = key + 'Id';
  if (state[idKey] === id && state[key]) return;
  await loadYouTubeApi();
  state[idKey] = id;
  $(wrapId).classList.remove('hidden');
  if (state[key]) { state[key].cueVideoById(id); return; }
  await new Promise((res) => {
    state[key] = new YT.Player(elId, {
      videoId: id,
      playerVars: { playsinline: 1, rel: 0, modestbranding: 1 },
      events: { onReady: res },
    });
  });
}
const karaokeId = () => parseYouTubeId($('ytUrl').value);
const originalId = () => parseYouTubeId($('ytOrigUrl').value);
const offsetSec = () => +$('ytStart').value || 0;
/** Seconds into the played video where the reference melody starts. */
const ytStart = () => (karaokeId() ? offsetSec() : 0);

/** Turn a song pack into a reference contour. */
function refFromPack(pack) {
  if (Math.abs((pack.hopSec || 0) - HOP_SEC) > 1e-6) throw new Error('Song pack was made with a different frame size.');
  const n = pack.midi.length;
  const midi = Float32Array.from(pack.midi, (v) => (v == null ? NaN : v));
  const db = Float32Array.from(pack.db || new Array(n).fill(-30), (v) => (v == null ? -100 : v));
  return { midi, db, n };
}

function usePack(pack, label) {
  state.ytRef = refFromPack(pack);
  state.syncMap = pack.syncMap || null; state.packStart = pack.startSec || 0;
  state.ytRefDur = state.ytRef.n * HOP_SEC;
  if (pack.youtubeId) $('ytUrl').value = `https://youtu.be/${pack.youtubeId}`;
  if (pack.originalId) $('ytOrigUrl').value = `https://youtu.be/${pack.originalId}`;
  $('ytStart').value = String(Math.round((pack.startSec || 0) * 1000) / 1000);
  state.ytLabel = label + (pack.method === 'subtract' ? ' (vocal from karaoke subtraction)' : pack.method === 'demucs' ? ' (vocal from Demucs)' : '');
  return onLinksChange();
}

function updatePackCommand() {
  const k = karaokeId(), o = originalId();
  const show = !!(k && o) && !state.ytRef;
  $('packCmd').classList.toggle('hidden', !show);
  if (!show) return;
  let title = state.cmdTitle || 'My song';
  if (!state.cmdTitle) try { title = state.origPlayer?.getVideoData?.().title || title; } catch {}
  title = title.replace(/["\\$`]/g, '');
  $('packCmdText').textContent = `python tools/make_song_pack.py --title "${title}" \\\n  --karaoke https://youtu.be/${k} \\\n  --original https://youtu.be/${o} \\\n  --offset ${offsetSec().toFixed(3)}`;
}

async function onLinksChange() {
  if (state.source !== 'youtube') return;
  const k = karaokeId(), o = originalId();
  const play = k || o;
  if (play) await setPlayerVideo('player', 'yt', 'ytWrap', play);
  if (k && o) await setPlayerVideo('origPlayer', 'ytOrig', 'ytOrigWrap', o);
  ['syncBoth', 'syncKara', 'syncOrig', 'syncStop'].forEach((b) => ($(b).disabled = !(k && o)));
  if (!state.ytRef && k && o) {
    const match = state.songList.find((s) => s.karaoke === k && (!s.original || s.original === o));
    if (match) return loadSongFile(match.file);
  }
  updatePackCommand();
  if (!state.ytRef) {
    $('recBtn').disabled = true;
    setStatus(!play ? '' : k && o ? 'Links set. Line them up by ear with Play both, then load a song pack (or an acapella) for the melody.'
      : 'Add both links, or load a song pack or acapella for the melody.');
    return;
  }
  if (!play) { setStatus('Add the YouTube link for this song.'); return; }
  setReference(state.ytRef, state.ytRefDur, state.ytLabel ? ` ${state.ytLabel}.` : '');
}
const maybeReadyYouTube = onLinksChange;

const onLinkTyped = () => { state.cmdTitle = null; onLinksChange(); };
$('ytUrl').addEventListener('change', onLinkTyped);
$('ytOrigUrl').addEventListener('change', onLinkTyped);
document.querySelectorAll('[data-nudge]').forEach((b) => b.addEventListener('click', () => {
  $('ytStart').value = String(Math.round((offsetSec() + +b.dataset.nudge) * 1000) / 1000);
  $('ytStart').dispatchEvent(new Event('input'));
}));
$('ytStart').addEventListener('input', () => { updatePackCommand(); if (state.sync) startSync(state.sync.which); }); // replay from the new offset
$('copyCmd').addEventListener('click', () => navigator.clipboard?.writeText($('packCmdText').textContent));

// Sync check: play both videos so you can line them up by ear
/** Original-video time matching karaoke time k. Packs for re-recorded karaoke carry a time map
 *  (tempo can differ slightly); nudging the offset shifts that map. */
function origTimeAt(k) {
  const m = state.ytRef && state.syncMap;
  if (!m || m.length < 2) return k - offsetSec();
  const kk = k - (offsetSec() - state.packStart);
  let lo = 0, hi = m.length - 1;
  if (kk <= m[0][0]) return m[0][1] + (kk - m[0][0]);
  if (kk >= m[hi][0]) return m[hi][1] + (kk - m[hi][0]);
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (m[mid][0] <= kk) lo = mid; else hi = mid; }
  const f = (kk - m[lo][0]) / (m[hi][0] - m[lo][0] || 1);
  return m[lo][1] + f * (m[hi][1] - m[lo][1]);
}
function resyncOriginal(force) {
  const kp = state.player, op = state.origPlayer;
  if (!kp || !op) return;
  const want = origTimeAt(kp.getCurrentTime());
  const diff = op.getCurrentTime() - want;
  if (force || Math.abs(diff) > 0.12) {
    if (want < 0) { op.pauseVideo(); op.seekTo(0, true); clearTimeout(state.sync.wait); state.sync.wait = setTimeout(() => op.playVideo(), -want * 1000); }
    else { op.seekTo(want, true); op.playVideo(); }
  }
}
function stopSync() {
  // Always pause both: either video may have been started from its own controls.
  if (state.sync) { clearInterval(state.sync.timer); clearTimeout(state.sync.wait); }
  try { state.player?.pauseVideo(); } catch {}
  try { state.origPlayer?.pauseVideo(); } catch {}
  state.sync = null;
}
function startSync(which) {
  stopSync();
  const kp = state.player, op = state.origPlayer;
  // Start where the original's 0:00 falls in the karaoke video (or at 0:00 if the karaoke starts later)
  const from = Math.max(0, offsetSec());
  state.sync = { both: which === 'both', which };
  if (which !== 'orig') { kp.seekTo(from, true); kp.playVideo(); }
  if (which === 'orig') { op.seekTo(Math.max(0, origTimeAt(from)), true); op.playVideo(); }
  // The YouTube iframe can ignore a pause sent while it is seeking/buffering, so re-send it.
  const silent = which === 'kara' ? op : which === 'orig' ? kp : null;
  if (silent) [0, 300, 1000].forEach((ms) => setTimeout(() => { if (state.sync?.which === which) silent.pauseVideo(); }, ms));
  if (which === 'both') {
    resyncOriginal(true);
    // Two separate players drift and buffer independently, so keep nudging the original.
    state.sync.timer = setInterval(() => { if (kp.getPlayerState() === 1) resyncOriginal(false); }, 1500);
  }
}
$('syncBoth').addEventListener('click', () => startSync('both'));
$('syncKara').addEventListener('click', () => startSync('kara'));
$('syncOrig').addEventListener('click', () => startSync('orig'));
$('syncStop').addEventListener('click', stopSync);

$('refFile').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    if (file.name.endsWith('.json') || file.type.includes('json')) {
      await usePack(JSON.parse(await file.text()), file.name);
    } else {
      const buf = await audioCtx().decodeAudioData(await file.arrayBuffer());
      state.ytRef = await analyzeVocal(buf); state.syncMap = null;
      state.ytRefDur = buf.duration; state.ytLabel = `Acapella ${file.name}`;
      onLinksChange();
    }
  } catch (err) { setStatus(`Could not read that reference: ${err.message || err}`); }
});
async function loadSongFile(file) {
  try {
    setStatus('Loading song…');
    const pack = await (await fetch(`songs/${file}`)).json();
    $('songSelect').value = 'pack:' + file;
    await usePack(pack, pack.title || file);
  } catch { setStatus('Could not load that song pack.'); }
}

/** A preset fills in both links (and the offset once someone has synced it). */
async function usePreset(p) {
  state.ytRef = null; state.syncMap = null; state.ytLabel = ''; state.cmdTitle = `${p.title} - ${p.artist}`;
  $('ytUrl').value = `https://youtu.be/${p.karaoke}`;
  $('ytOrigUrl').value = `https://youtu.be/${p.original}`;
  $('ytStart').value = (p.offset ?? 0).toFixed(2);
  await onLinksChange();
  if (!state.ytRef) {
    setStatus(`${p.artist} – ${p.title}: links filled in. ${p.offset == null ? 'Line them up with Play both, then' : 'Then'} make a song pack with the command below to start scoring.`);
  }
}

$('songSelect').addEventListener('change', (e) => {
  const v = e.target.value;
  if (v.startsWith('pack:')) loadSongFile(v.slice(5));
  else if (v.startsWith('preset:')) usePreset(state.presets[+v.slice(7)]);
});
(async function loadSongList() {
  const get = async (f) => { try { return await (await fetch(f, { cache: 'no-cache' })).json(); } catch { return []; } };
  [state.songList, state.presets] = await Promise.all([get('songs/index.json'), get('songs/presets.json')]);
  const group = (label, items) => {
    if (!items.length) return;
    const g = document.createElement('optgroup'); g.label = label;
    items.forEach(([value, text]) => { const o = document.createElement('option'); o.value = value; o.textContent = text; g.appendChild(o); });
    $('songSelect').appendChild(g);
  };
  const packed = new Set(state.songList.map((s) => s.karaoke));
  group('Ready to score', state.songList.map((s) => ['pack:' + s.file, s.title]));
  group('Presets (sync + song pack needed)', state.presets
    .map((p, i) => [p, i]).filter(([p]) => !packed.has(p.karaoke))
    .map(([p, i]) => ['preset:' + i, `${p.artist} – ${p.title}`]));
  if (!state.songList.length && !state.presets.length) $('songSelect').options[0].textContent = 'No songs yet';
})();

/**
 * Place a mic recording onto the reference timeline using (ctxTime, videoTime) samples taken
 * while the video played. Handles buffering pauses and seeks: each stretch of steady playback
 * gets its own offset. getCurrentTime() can lag a little, so a high percentile is used.
 */
function takeOnTimeline(take, sr, startFrame, map, startSec, durSec) {
  const out = new Float32Array(Math.ceil(durSec * sr));
  const segs = [];
  let cur = null;
  for (const [c, v] of map) {
    const k = v - c;
    if (!cur || Math.abs(k - cur.ks[cur.ks.length - 1]) > 0.25) { cur = { c0: c, c1: c, ks: [] }; segs.push(cur); }
    cur.ks.push(k); cur.c1 = c;
  }
  for (const s of segs) {
    if (s.ks.length < 5) continue;
    const ks = s.ks.slice().sort((a, b) => a - b);
    const k = ks[Math.floor(ks.length * 0.9)];
    const i0 = Math.max(0, Math.round(s.c0 * sr) - startFrame), i1 = Math.min(take.length, Math.round(s.c1 * sr) - startFrame);
    const shift = Math.round((k - startSec) * sr) + startFrame; // out index = ctx frame + shift
    for (let i = i0; i < i1; i++) {
      const o = i + shift;
      if (o >= 0 && o < out.length) out[o] = take[i];
    }
  }
  return out;
}

// ---------- Mode ----------
const mode = () => document.querySelector('input[name=mode]:checked').value;
document.querySelectorAll('input[name=mode]').forEach((r) => r.addEventListener('change', () => {
  $('modeHint').textContent = mode() === 'headphones'
    ? 'With headphones the mic only hears you, so scores are most accurate.'
    : 'The browser tries to cancel the music from the mic. Keep speakers low and close to the screen, and turn the guide vocal off, because any leftover vocal gets scored as you.';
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

async function openMic(ctx) {
  const headphones = mode() === 'headphones';
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: !headphones, noiseSuppression: !headphones, autoGainControl: false, channelCount: 1 },
    });
  } catch (err) {
    alertMsg('Microphone access was blocked. Allow it in your browser and try again.');
    return null;
  }
  if (!workletReady) {
    const url = URL.createObjectURL(new Blob([RECORDER_WORKLET], { type: 'application/javascript' }));
    workletReady = ctx.audioWorklet.addModule(url);
  }
  await workletReady;
  const src = ctx.createMediaStreamSource(stream);
  const rec = new AudioWorkletNode(ctx, 'rec', { numberOfInputs: 1, numberOfOutputs: 1, channelCount: 1 });
  const sink = ctx.createGain(); sink.gain.value = 0; // keeps the worklet pulled without echoing the mic
  const analyser = ctx.createAnalyser(); analyser.fftSize = 4096;
  src.connect(rec).connect(sink).connect(ctx.destination);
  src.connect(analyser);
  const chunks = [];
  rec.port.onmessage = (e) => chunks.push(e.data);
  return { stream, rec, analyser, chunks };
}

function livePitch(analyser, tbuf, sr) {
  analyser.getFloatTimeDomainData(tbuf);
  const x = resample(tbuf, sr);
  let e = 0; for (let i = 0; i < WIN && i < x.length; i++) e += x[i] * x[i];
  const db = 10 * Math.log10(e / WIN + 1e-12);
  if (db > -50 && x.length >= WIN) { const f = yinFrame(x, 0); if (f > 0) return hzToMidi(f); }
  return NaN;
}

async function startRecording() {
  if (state.source === 'youtube') return startYouTubeRecording();
  const ctx = audioCtx();
  await ctx.resume();
  const mic = await openMic(ctx);
  if (!mic) return;

  const sources = [];
  const play = (buf, vol) => {
    if (!buf) return;
    const s = ctx.createBufferSource(); s.buffer = buf;
    const g = ctx.createGain(); g.gain.value = vol;
    s.connect(g).connect(ctx.destination);
    sources.push({ s, g });
  };
  play(state.backing, +$('backingVol').value);
  play(state.vocal, +$('guideVol').value);
  const startAt = ctx.currentTime + 0.3;
  sources.forEach(({ s }) => s.start(startAt));
  // Account for output + input buffering so the take lines up with what you heard.
  const latency = (ctx.outputLatency || 0) + (ctx.baseLatency || 0);
  mic.rec.port.postMessage({ start: Math.round((startAt + latency) * ctx.sampleRate) });

  const duration = Math.max(state.vocal.duration, state.backing?.duration || 0);
  const trail = [];
  const r = { ...mic, ctx, sources, raf: 0, kind: 'files' };
  state.recording = r;
  $('recBtn').disabled = true; $('stopBtn').disabled = false;
  $('results').classList.add('hidden');

  const tbuf = new Float32Array(mic.analyser.fftSize);
  const tick = () => {
    const t = ctx.currentTime - startAt;
    const m = livePitch(mic.analyser, tbuf, ctx.sampleRate);
    if (t >= 0) trail.push([t, m]);
    $('liveNote').textContent = Number.isNaN(m) ? '' : noteName(m);
    $('clock').textContent = `${fmt(Math.max(0, t))} / ${fmt(duration)}`;
    drawLive(t, trail);
    if (t >= duration + 0.5) { stopRecording(); return; }
    r.raf = requestAnimationFrame(tick);
  };
  r.raf = requestAnimationFrame(tick);
}

async function startYouTubeRecording() {
  const p = state.player;
  if (!p) return;
  stopSync();
  const startSec = ytStart();
  // Start the video inside the click so mobile browsers allow playback; 3 s lead-in.
  p.seekTo(Math.max(0, startSec - 3), true);
  p.playVideo();
  const ctx = audioCtx();
  await ctx.resume();
  const mic = await openMic(ctx);
  if (!mic) { p.pauseVideo(); return; }
  const startFrame = Math.round((ctx.currentTime + 0.05) * ctx.sampleRate);
  mic.rec.port.postMessage({ start: startFrame });

  const duration = state.ytRefDur;
  const map = [], trail = [];
  const r = { ...mic, ctx, sources: [], raf: 0, kind: 'youtube', map, startFrame, startSec, duration };
  state.recording = r;
  $('recBtn').disabled = true; $('stopBtn').disabled = false;
  $('results').classList.add('hidden');

  const tbuf = new Float32Array(mic.analyser.fftSize);
  const PLAYING = 1, ENDED = 0;
  const tick = () => {
    const now = ctx.currentTime;
    const st = p.getPlayerState();
    if (st === PLAYING) map.push([now, p.getCurrentTime()]);
    // Smooth video clock: recent offset estimate applied to the audio clock
    let vt = p.getCurrentTime();
    if (map.length > 5 && st === PLAYING) {
      const ks = map.slice(-30).map(([c, v]) => v - c).sort((a, b) => a - b);
      vt = now + ks[Math.floor(ks.length * 0.9)];
    }
    const t = vt - startSec;
    const m = livePitch(mic.analyser, tbuf, ctx.sampleRate);
    if (t >= 0 && st === PLAYING) trail.push([t, m]);
    $('liveNote').textContent = Number.isNaN(m) ? '' : noteName(m);
    $('clock').textContent = t < 0 ? `Starts in ${Math.ceil(-t)}…` : `${fmt(t)} / ${fmt(duration)}`;
    drawLive(t, trail);
    if (t >= duration + 0.5 || (st === ENDED && map.length)) { stopRecording(); return; }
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
  if (r.kind === 'youtube') state.player.pauseVideo();
  r.stream.getTracks().forEach((t) => t.stop());
  $('stopBtn').disabled = true;
  $('liveNote').textContent = 'Scoring…';
  await new Promise((res) => setTimeout(res, 150)); // let the last chunks arrive
  const len = r.chunks.reduce((s, c) => s + c.length, 0);
  let take = new Float32Array(len);
  let o = 0; for (const c of r.chunks) { take.set(c, o); o += c.length; }
  if (r.kind === 'youtube') take = takeOnTimeline(take, r.ctx.sampleRate, r.startFrame, r.map, r.startSec, r.duration);
  state.take = take; state.takeRate = r.ctx.sampleRate; state.takeKind = r.kind;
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

const VIEWS = {
  pitch: { title: 'Pitch: you vs the original vocal', legend: '<span class="ref">Original vocal</span><span class="you">You (aligned)</span>' },
  loud: { title: 'Loudness: you vs the original vocal', legend: '<span class="ref">Original vocal</span><span class="you">You (aligned)</span>' },
  voice: { title: 'Voice activity: when you sang vs the original', legend: '<span class="ref">Original sings</span><span class="you">You sing</span><span class="gap">Missed</span><span class="extra">Extra</span>' },
};
const resultView = () => document.querySelector('input[name=view]:checked')?.value || 'pitch';

function zscore(arr, mask) {
  let s = 0, s2 = 0, n = 0;
  for (let i = 0; i < arr.length; i++) if (mask(i) && Number.isFinite(arr[i])) { s += arr[i]; s2 += arr[i] * arr[i]; n++; }
  const mu = n ? s / n : 0, sd = n ? Math.sqrt(Math.max(1e-9, s2 / n - mu * mu)) : 1;
  return Float32Array.from(arr, (v) => (Number.isFinite(v) ? (v - mu) / sd : NaN));
}

function drawResultPlot(res, playFrame = state.playhead?.frame ?? -1) {
  const c = $('pitchPlot');
  const { g, w, h } = setupCanvas(c);
  const view = resultView();
  const n = state.ref.n, dur = n * HOP_SEC;
  const X = (i) => (i * HOP_SEC / dur) * w;
  const refVoiced = (i) => !Number.isNaN(state.ref.midi[i]);
  // Shade the phrase being played
  const ph = state.playhead?.phrase;
  if (ph) {
    g.fillStyle = cssVar('--accent'); g.globalAlpha = 0.08;
    g.fillRect(X(ph.startSec / HOP_SEC), 0, X(ph.endSec / HOP_SEC) - X(ph.startSec / HOP_SEC), h);
    g.globalAlpha = 1;
  }
  const line = (arr, Y, color, width) => {
    g.strokeStyle = color; g.lineWidth = width; g.lineCap = 'round'; g.beginPath();
    let pen = false;
    for (let i = 0; i < n; i++) {
      const v = arr[i];
      if (!Number.isFinite(v)) { pen = false; continue; }
      if (pen) g.lineTo(X(i), Y(v)); else g.moveTo(X(i), Y(v));
      pen = true;
    }
    g.stroke();
  };
  let hint = '';
  if (view === 'pitch') {
    const [lo, hi] = state.refRange;
    const Y = (m) => h - ((m - lo) / (hi - lo)) * h;
    drawPitchAxis(g, w, h, lo, hi);
    line(state.ref.midi, Y, cssVar('--ref'), 4);
    line(res.alignedMidi, Y, cssVar('--you'), 1.5);
    hint = 'Your notes are shown in the original\'s octave, so only how sharp or flat you were shows.';
  } else if (view === 'loud') {
    // Each line is scaled to its own average over the sung parts, so mic volume doesn't matter:
    // what counts is that they swell and fade together.
    const r = zscore(res.refDb, refVoiced), u = zscore(res.alignedDb, refVoiced);
    const Y = (z) => h / 2 - (Math.max(-3, Math.min(3, z)) / 3) * (h / 2 - 8);
    g.strokeStyle = cssVar('--line'); g.lineWidth = 1;
    g.beginPath(); g.moveTo(0, h / 2); g.lineTo(w, h / 2); g.stroke();
    g.fillStyle = cssVar('--muted'); g.font = '11px system-ui';
    g.fillText('louder', 4, 14); g.fillText('softer', 4, h - 6);
    line(r, Y, cssVar('--ref'), 3);
    line(u, Y, cssVar('--you'), 1.5);
    hint = 'Both lines are scaled to their own average, so your mic volume doesn\'t matter. They should rise and fall together.';
  } else {
    const top = h * 0.22, bot = h * 0.62, bh = h * 0.2;
    let refN = 0, both = 0, extra = 0, youN = 0;
    // Draw runs of equal state (one rect per run, so there are no hairline gaps between frames)
    const runs = (pred, paint) => {
      let s0 = -1;
      for (let i = 0; i <= n; i++) {
        const on = i < n && pred(i);
        if (on && s0 < 0) s0 = i;
        if (!on && s0 >= 0) { paint(X(s0), X(i)); s0 = -1; }
      }
    };
    const uvAt = (i) => res.alignedVoiced[i] === 1;
    for (let i = 0; i < n; i++) {
      if (refVoiced(i)) { refN++; if (uvAt(i)) both++; }
      if (uvAt(i)) { youN++; if (!refVoiced(i)) extra++; }
    }
    const warn = cssVar('--warn'), acc = cssVar('--accent');
    g.globalAlpha = 0.3; g.fillStyle = warn;
    runs((i) => refVoiced(i) && !uvAt(i), (a, b) => g.fillRect(a, 0, b - a, h));
    g.globalAlpha = 0.18; g.fillStyle = acc;
    runs((i) => uvAt(i) && !refVoiced(i), (a, b) => g.fillRect(a, 0, b - a, h));
    g.globalAlpha = 1; g.fillStyle = cssVar('--ref');
    runs(refVoiced, (a, b) => g.fillRect(a, top, b - a, bh));
    g.fillStyle = cssVar('--you');
    runs(uvAt, (a, b) => g.fillRect(a, bot, b - a, bh));
    g.fillStyle = cssVar('--muted'); g.font = '11px system-ui';
    g.fillText('Original', 4, top - 4); g.fillText('You', 4, bot - 4);
    hint = `You sang during ${refN ? Math.round((100 * both) / refN) : 0}% of the original's sung time`
      + (youN ? `, and ${Math.round((100 * extra) / youN)}% of your singing fell where the original is silent.` : '.');
  }
  if (playFrame >= 0) {
    g.strokeStyle = cssVar('--accent'); g.lineWidth = 2;
    g.beginPath(); g.moveTo(X(playFrame), 0); g.lineTo(X(playFrame), h); g.stroke();
  }
  $('plotTitle').textContent = VIEWS[view].title;
  $('plotLegend').innerHTML = VIEWS[view].legend;
  $('plotHint').textContent = hint;
}
document.querySelectorAll('input[name=view]').forEach((r) => r.addEventListener('change', () => state.result && drawResultPlot(state.result)));

function showResults(res) {
  $('results').classList.remove('hidden');
  $('overall').textContent = res.overall;
  for (const [k, bar, val] of [['pitch', 'pitchBar', 'pitchVal'], ['timing', 'timingBar', 'timingVal'], ['loudness', 'loudBar', 'loudVal']]) {
    $(bar).style.width = res[k] + '%'; $(val).textContent = res[k];
  }
  $('resultMeta').textContent = `Detected latency ${res.latencyMs} ms (ignored for scoring). Average timing drift ${res.meanAbsOffsetMs} ms. Weights: pitch 50%, timing 30%, loudness 20%.`;
  state.playhead = null;
  drawResultPlot(res);
  const list = $('phraseList');
  list.innerHTML = '';
  res.phrases.forEach((p, k) => {
    const li = document.createElement('li');
    const tags = p.tags.length ? p.tags.map((t) => `<span>${t}</span>`).join('') : '<span class="ok">on point</span>';
    const timing = Math.abs(p.timingMs) < 40 ? 'on time' : p.timingMs > 0 ? `${p.timingMs} ms late` : `${-p.timingMs} ms early`;
    li.innerHTML = `<div class="top"><b>${fmt(p.startSec)}</b><span>pitch ${p.pitch}</span></div>`
      + `<div class="meta">${p.biasCents > 0 ? '+' : ''}${p.biasCents}¢ avg · ${timing}</div><div class="tags">${tags}</div>`;
    li.title = 'Play your take from this phrase';
    li.addEventListener('click', () => playTakeFrom(p.startSec));
    li.dataset.k = k;
    list.appendChild(li);
  });
  $('results').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

/** Reference frame that your take is at, for a take time in seconds (follows the DTW match). */
function refFrameAtTake(sec) {
  const m = state.result?.match;
  if (!m) return -1;
  const j = sec / HOP_SEC;
  // m is non-decreasing over the matched frames; unmatched (-1) frames only sit at the ends.
  let first = 0, last = m.length - 1;
  while (first <= last && m[first] < 0) first++;
  while (last >= first && m[last] < 0) last--;
  let lo = first, hi = last, best = -1;
  while (lo <= hi) { const mid = (lo + hi) >> 1; if (m[mid] <= j) { best = mid; lo = mid + 1; } else hi = mid - 1; }
  return best;
}
/** Take time (seconds) where your singing for reference time `sec` is. */
function takeTimeAtRef(sec) {
  const m = state.result?.match;
  let i = Math.max(0, Math.round(sec / HOP_SEC));
  while (m && i < m.length && m[i] < 0) i++;
  return m && i < m.length ? m[i] * HOP_SEC : sec;
}

function startPlayhead(ctxStart, takeOffset = 0) {
  stopPlayhead();
  const ctx = audioCtx(), res = state.result;
  const items = [...$('phraseList').children];
  const end = state.take.length / state.takeRate;
  const tick = () => {
    const t = ctx.currentTime - ctxStart + takeOffset;
    if (t > end || !state.playhead) { stopPlayhead(); return; }
    const frame = refFrameAtTake(Math.max(0, t));
    const sec = frame * HOP_SEC;
    const k = res.phrases.findIndex((p) => sec >= p.startSec && sec <= p.endSec + 0.3);
    if (k !== state.playhead.k) {
      items.forEach((li) => li.classList.toggle('active', +li.dataset.k === k));
      if (k >= 0) items[k].scrollIntoView({ block: 'nearest' });
      state.playhead.k = k;
    }
    state.playhead.phrase = k >= 0 ? res.phrases[k] : null;
    state.playhead.frame = frame;
    drawResultPlot(res, frame);
    state.playhead.raf = requestAnimationFrame(tick);
  };
  state.playhead = { k: -2, frame: -1, phrase: null, raf: requestAnimationFrame(tick) };
}
function stopPlayhead() {
  if (state.playhead) cancelAnimationFrame(state.playhead.raf);
  state.playhead = null;
  [...$('phraseList').children].forEach((li) => li.classList.remove('active'));
  if (state.result) drawResultPlot(state.result, -1);
}

// ---------- Playback / export ----------
function takeBuffer() {
  const ctx = audioCtx();
  const b = ctx.createBuffer(1, state.take.length, state.takeRate);
  b.copyToChannel(state.take, 0);
  return b;
}
let playing = [];
function stopPlayback() {
  playing.forEach((s) => { try { s.stop(); } catch {} }); playing = [];
  stopPlayhead();
  if (state.player && !state.recording) state.player.pauseVideo();
}
function playBuf(buf, when, vol = 1, offset = 0) {
  const ctx = audioCtx();
  const s = ctx.createBufferSource(); s.buffer = buf;
  const g = ctx.createGain(); g.gain.value = vol;
  s.connect(g).connect(ctx.destination); s.start(when, offset); playing.push(s);
}
async function playTakeFrom(refSec) {
  stopPlayback(); const ctx = audioCtx(); await ctx.resume();
  const from = Math.max(0, takeTimeAtRef(refSec) - 0.3);
  const t = ctx.currentTime + 0.05;
  playBuf(takeBuffer(), t, 1, from);
  startPlayhead(t, from);
}
$('playTake').addEventListener('click', () => playTakeFrom(0));
$('pitchPlot').addEventListener('click', (e) => {
  if (!state.result) return;
  const r = e.currentTarget.getBoundingClientRect();
  playTakeFrom(((e.clientX - r.left) / r.width) * state.ref.n * HOP_SEC);
});
$('playMix').addEventListener('click', async () => {
  stopPlayback(); const ctx = audioCtx(); await ctx.resume();
  const lag = (state.result?.latencyMs || 0) / 1000;
  if (state.takeKind === 'youtube' && state.player) {
    // Start the video at the reference start (shifted by your latency), then the take once it plays.
    const p = state.player;
    p.seekTo(Math.max(0, ytStart() + lag), true); p.playVideo();
    const wait = () => {
      if (p.getPlayerState() !== 1) return requestAnimationFrame(wait);
      const now = audioCtx().currentTime;
      playBuf(takeBuffer(), now); startPlayhead(now);
    };
    wait();
    return;
  }
  const t = ctx.currentTime + 0.1;
  if (state.backing) playBuf(state.backing, t + lag, 0.6);
  playBuf(takeBuffer(), t);
  startPlayhead(t);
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

setSource('youtube');
window.addEventListener('resize', () => { if (!state.recording) drawLive(0, []); if (state.result) drawResultPlot(state.result); });
if (new URLSearchParams(location.search).has('debug')) window.kanaroke = { state, takeOnTimeline };
