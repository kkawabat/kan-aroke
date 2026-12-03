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

## Songs from YouTube

The app can play a YouTube video (the karaoke or instrumental version) and score you against a
**song pack**: the original vocal's pitch contour, lined up to that video. The browser can't read
a YouTube embed's audio, so packs are made once, offline:

```
pip install numpy scipy yt-dlp          # plus ffmpeg and node
python tools/make_song_pack.py --title "Song - Artist" \
    --original https://youtu.be/ORIGINAL --karaoke https://youtu.be/KARAOKE
```

It downloads both, lines them up, subtracts the karaoke track from the original to leave the
vocal, checks whether that actually worked, pitch-tracks the result with the app's own tracker,
and writes `songs/<slug>.json` (a few hundred KB, no audio), listed in `songs/index.json`,
and it shows up in the song picker.
Listen to `.cache/vocal_preview.wav` to sanity-check the extracted vocal.

**When subtraction works:** the karaoke video is the *official instrumental* from the same master
(same recording, vocals removed). Volume, EQ and limiting differences are fine.
**When it doesn't:** karaoke channels that re-record the backing (most "karaoke version" uploads),
a different key, or a different edit. The script detects this (key check, waveform match, and
how much instrumental survives in unsung parts) and, with `pip install demucs`, falls back to
Demucs vocal separation on the original. `--method demucs` forces that.

**In the app:** paste the karaoke link and the original link, then use **Play both** with the
offset nudges until the two lock together by ear (no echo or doubled drums). The app shows the
exact `make_song_pack.py` command with both links and your offset filled in; the script uses that
offset as its starting point and refines it from the audio (or keeps yours when the two are
different recordings). Packs it writes into `songs/` are added to `songs/index.json`
automatically, and entering the same two links later loads the saved pack.

To build packs for every preset in one go (offsets included): `python tools/build_presets.py`.
Install Demucs too (`pip install demucs`), since most karaoke uploads are re-recordings.

`songs/presets.json` lists songs with a karaoke link and an original link (all checked as embeddable). Picking one fills both links; add an `"offset"` once you have synced it.

You can also skip the pack and upload an acapella in the YouTube tab (lined up with the original).

`python tests/subtraction_eval.py` reruns the synthetic stress test of the subtraction.

**Re-recorded karaoke** (most karaoke channels) can't be lined up by waveform, and beat-level
fingerprints repeat every beat, so they can land a beat or a bar off. For those the script takes
the vocal from Demucs and aligns the karaoke to the original's instrumental stem by **chords**:
DTW over chroma sequences of the whole song (trying all 12 keys), then a nudge of at most 0.2 s
to where the drum onsets line up, fitted as one steady tempo wherever the song isn't edited.
The vocal contour is mapped onto the karaoke's own timing, and the pack's `syncMap` lets
"Play both" follow small tempo differences. `python tests/alignment_eval.py` checks this on
synthetic re-recordings (other tempo, key, intro, a cut chorus); it should stay within ~20 ms.

## Files

- `dsp.js`: YIN pitch tracking, loudness, banded DTW alignment, scoring. No DOM, so it is testable in Node.
- `worker.js`: runs feature extraction off the main thread.
- `app.js`: UI, mic capture (AudioWorklet), YouTube embed sync, playback, live pitch view, results, demo song synth.
- `tools/make_song_pack.py`, `tools/contour.mjs`: offline song pack builder.
- `songs/`: song packs and `index.json`.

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

Pitch tracking keeps every YIN dip as a candidate (plus an implied octave either side) and picks one path with Viterbi, charging for any move faster than a voice can make (about 100 semitones per second, so 2 per 20 ms frame). A one-frame octave spike pays that twice and loses; a held octave leap pays once and stays. `node tests/pitchtrack.test.mjs` checks both.

`node tests/dsp.test.mjs` scores synthetic singers (on pitch, late, sharp, flat, octave down, wrong melody, silence) and prints the results.

## Deploy

Every push to `main` runs the tests and publishes to GitHub Pages via `.github/workflows/pages.yml`. No build step.
