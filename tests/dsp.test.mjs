import { extractFeatures, scoreTake } from '../dsp.js';
const SR = 44100;
// melody: [midi, durSec] ; null = rest
const mel = [[60,.5],[62,.5],[64,.5],[null,.5],[65,.4],[67,.6],[69,.5],[null,.6],[67,.5],[65,.5],[64,1],[null,.5],[62,.5],[60,1]];
function synth(melody, {cents=0, delay=0, gain=1, timeJitter=0, noise=0, octave=0, seed=1}={}) {
  let r=seed; const rnd=()=>((r=(r*16807)%2147483647)/2147483647);
  const total = melody.reduce((s,[,d])=>s+d,0)+delay+1;
  const out = new Float32Array(Math.ceil(total*SR));
  let t = delay, ph = 0;
  for (const [m,d] of melody) {
    const dd = d + (timeJitter? (rnd()-.5)*timeJitter:0);
    const n0 = Math.floor(t*SR), n1 = Math.floor((t+dd)*SR);
    if (m!==null) {
      const f = 440*2**((m+octave*12+cents/100-69)/12);
      for (let n=n0;n<n1 && n<out.length;n++){
        const tt=(n-n0)/SR; const env=Math.min(1,tt/.03,(n1-n)/SR/.05);
        const vib = 1+0.004*Math.sin(2*Math.PI*5.5*tt);
        ph += 2*Math.PI*f*vib/SR;
        out[n]=gain*env*(0.6*Math.sin(ph)+0.25*Math.sin(2*ph)+0.1*Math.sin(3*ph));
      }
    }
    t+=dd;
  }
  if (noise) for (let n=0;n<out.length;n++) out[n]+=noise*(rnd()*2-1);
  return out;
}
const ref = extractFeatures(synth(mel), SR);
const cases = {
  perfect: synth(mel),
  'latency 120ms + 20c sharp': synth(mel,{delay:.12,cents:20}),
  'octave down, noisy, quiet': synth(mel,{octave:-1,noise:.02,gain:.3,delay:.08}),
  'timing sloppy': synth(mel,{delay:.1,timeJitter:.25,seed:7}),
  'flat 80c': synth(mel,{cents:-80,delay:.1}),
  'wrong melody': synth(mel.map(([m,d])=>[m===null?null:m+[3,-4,5,2][Math.floor(m)%4],d]),{delay:.1}),
  'silence/noise': (()=>{const a=synth(mel,{gain:0,noise:.01});return a;})(),
};
const expect = { perfect:[95,100], 'latency 120ms + 20c sharp':[95,100], 'octave down, noisy, quiet':[90,100], 'timing sloppy':[75,95], 'flat 80c':[75,95], 'wrong melody':[0,35], 'silence/noise':[0,5] };
let failed = 0;
for (const [k,v] of Object.entries(cases)) {
  const t0=Date.now(); const s = scoreTake(ref, extractFeatures(v,SR));
  const [lo,hi]=expect[k]; if (s.overall<lo||s.overall>hi) { failed++; console.log(`FAIL ${k}: overall ${s.overall} not in [${lo}, ${hi}]`); }
  console.log(k.padEnd(28), JSON.stringify({o:s.overall,p:s.pitch,t:s.timing,l:s.loudness,lat:s.latencyMs,off:s.meanAbsOffsetMs}), s.phrases.map(p=>p.tags.join('/')||'ok').join(' | '), (Date.now()-t0)+'ms');
}
if (failed) { console.log(`${failed} case(s) failed`); process.exit(1); } else console.log('All scoring cases in expected ranges');
