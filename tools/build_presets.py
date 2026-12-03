#!/usr/bin/env python3
"""Build song packs for every song in songs/presets.json, offline.

For each preset this downloads the karaoke and original videos' audio, finds the offset between
them by cross-correlation, extracts the original vocal (karaoke subtraction, or Demucs when the
karaoke is a re-recording), and pitch/loudness-tracks it into songs/<slug>.json. The detected
offset is written back into presets.json so the app's sync check starts in the right place.

  pip install numpy scipy yt-dlp demucs     # plus ffmpeg and node
  python tools/build_presets.py             # only songs without a pack yet
  python tools/build_presets.py --all       # rebuild everything
  python tools/build_presets.py --only "Yellow"

Then commit songs/ and push; the songs show up under "Ready to score".
"""
import argparse
import json
import os
import re
import sys
import traceback
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import make_song_pack as msp  # noqa: E402

SONGS = os.path.join(REPO, 'songs')


def slug(s):
    return re.sub(r'[^a-z0-9]+', '-', s.lower()).strip('-')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--all', action='store_true', help='rebuild songs that already have a pack')
    p.add_argument('--only', help='only presets whose title contains this text')
    p.add_argument('--method', choices=['auto', 'subtract', 'demucs'], default='auto')
    args = p.parse_args()

    presets_path = os.path.join(SONGS, 'presets.json')
    with open(presets_path) as f:
        presets = json.load(f)

    results = []
    for preset in presets:
        title = f'{preset["title"]} - {preset["artist"]}'
        if args.only and args.only.lower() not in title.lower():
            continue
        out = os.path.join(SONGS, slug(title) + '.json')
        if os.path.exists(out) and not args.all:
            print(f'= {title}: pack exists, skipping (use --all to rebuild)')
            continue
        print(f'\n=== {title} ===', flush=True)
        try:
            pack = msp.build(SimpleNamespace(
                original=f'https://www.youtube.com/watch?v={preset["original"]}',
                karaoke=f'https://www.youtube.com/watch?v={preset["karaoke"]}',
                play='karaoke', method=args.method, title=title, out=out,
                offset=None, cache=os.path.join(REPO, '.cache', slug(title))))
            preset['offset'] = round(pack['startSec'], 3)
            d = pack['diagnostics']
            results.append((title, 'ok', pack['startSec'], pack['method'] + ('/chords' if d.get('alignment') == 'chords' else ''),
                            d.get('chordMatch', d.get('subtraction', '-')), d.get('keyShift', '-'), d.get('voicedFraction', '-')))
        except Exception as e:  # keep going with the other songs
            traceback.print_exc()
            results.append((title, f'FAILED: {e}', None, None, None, None, None))
        with open(presets_path, 'w') as f:  # save offsets as we go
            f.write('[\n' + ',\n'.join('  ' + json.dumps(x, ensure_ascii=False) for x in presets) + '\n]\n')

    print('\nSong'.ljust(52), 'status  offset  method          match/subtr  key  voiced')
    for t, st, off, m, sub, leak, v in results:
        print(t[:50].ljust(51), st[:7].ljust(7), f'{off:6.2f}' if off is not None else '     -',
              str(m).ljust(15), str(sub).ljust(12), str(leak).rjust(4), str(v).rjust(7))
    print('\nListen to .cache/<song>/vocal_preview.wav for any song whose score feels off.')


if __name__ == '__main__':
    main()
