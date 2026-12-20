"""
Analyse songs and print a chord sheet with a capo suggestion (Day 4).

Usage (repo root, .venv active):
    python scripts/analyze.py data/songs                        # every song in the folder
    python scripts/analyze.py "data/songs/my song.mp3"
    python scripts/analyze.py data/songs --capo 0               # chords as they sound, no capo
    python scripts/analyze.py data/songs --full-mix             # skip Demucs (fast)
    python scripts/analyze.py data/songs --stems other bass     # choose which Demucs stems to use

By default the 'other' stem from Demucs is analysed (best on real songs, Day 4). The first time a
song is separated takes ~15 min on a laptop CPU; after that it's cached in data/stems/.

Writes data/results/<song>.json (what the web app will load in Day 5-6).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from chordscope.pipeline import REPO_ROOT, analyze, chord_sheet  # noqa: E402

AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--capo", type=int, default=None, help="show shapes for this capo (default: suggested)")
    ap.add_argument("--stems", nargs="+", default=None, choices=["drums", "bass", "other", "vocals"],
                    help="analyse these Demucs stems (default: the 'other' stem, see pipeline.DEFAULT_STEMS)")
    ap.add_argument("--full-mix", action="store_true",
                    help="skip Demucs and analyse the full mix (fast, slightly less accurate)")
    ap.add_argument("--frames", action="store_true", help="decode per frame instead of per beat")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    files: list[Path] = []
    for p in map(Path, args.paths):
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in AUDIO_EXT) if p.is_dir() else [p]

    out_dir = REPO_ROOT / "data" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        stems = None if args.full_mix else (tuple(args.stems) if args.stems else "default")
        res = analyze(f, stems=stems, beats=not args.frames,
                      use_cache=not args.no_cache, verbose=True)
        suffix = "" if not args.stems else "." + "+".join(args.stems)
        suffix = ".fullmix" if args.full_mix else suffix
        out = out_dir / f"{f.stem}{suffix}.json"
        out.write_text(json.dumps(res, indent=1))
        print("\n" + chord_sheet(res, capo=args.capo))
        print("\nother capo options: " + " | ".join(
            f"{'no capo' if o['capo'] == 0 else 'capo ' + str(o['capo'])} ({o['difficulty']:.2f})"
            for o in res["capo"]))
        print(f"saved {out.relative_to(REPO_ROOT)}\n" + "-" * 70)


if __name__ == "__main__":
    main()
