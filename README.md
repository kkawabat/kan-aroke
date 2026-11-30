# Kan-aroke

Live at https://games.kankawabata.com/kan-aroke/

![Score screen](docs/screenshot-results.png)

A browser karaoke app that records you singing along and scores pitch, timing and loudness against a reference vocal. Everything runs client-side; nothing is uploaded.

## Run locally

ES modules and the microphone need a local server (or HTTPS):

```
cd kan-aroke
python3 -m http.server 8000   # or: npx serve
```

Open http://localhost:8000, click **Load demo melody** (or upload a backing track plus an acapella), put on headphones and press **Start singing**.

## Files

- `dsp.js`: YIN pitch tracking, loudness, banded DTW alignment, scoring. No DOM, so it is testable in Node.
- `worker.js`: runs feature extraction off the main thread.
- `app.js`: UI, mic capture (AudioWorklet), playback, live pitch view, results, demo song synth.

## How scoring works

1. Pitch (YIN, 70 to 1000 Hz) and loudness are extracted every 20 ms from the reference vocal and your take.
2. A constant delay (device or Bluetooth latency) is estimated and ignored.
3. DTW aligns your take to the reference within ±300 ms, so small drift is tolerated but singing the wrong section is not.
4. Scores (0 to 100): pitch 50% (full marks within ±50 cents, zero at 200, octave errors forgiven), timing 30% (mean drift from the aligned beat, counted only when pitch is roughly right), loudness 20% (correlation of your loudness shape with the vocal's, so mic gain doesn't matter).
5. Each phrase gets tags: flat, sharp, rushing, dragging, missed notes.

## Capture modes

- **Headphones** (default): echo cancellation, noise suppression and auto gain are off for the cleanest signal.
- **Speakers + echo cancellation** (experimental): uses the browser's built-in echo cancellation. Leftover music in the mic can be scored as you, so the guide vocal is muted in this mode.

## Tests

`node tests/dsp.test.mjs` scores synthetic singers (on pitch, late, sharp, flat, octave down, wrong melody, silence) and prints the results.

## Deploy

Every push to `main` runs the tests and publishes to GitHub Pages via `.github/workflows/pages.yml`. No build step.
