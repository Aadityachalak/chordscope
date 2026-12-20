"""
Recognize chords in audio files and print a timeline.

Usage (from the repo root, with .venv active):
    python scripts/recognize.py data/test_audio/pop_C_G_Am_F.wav
    python scripts/recognize.py data/test_audio            # every audio file in a folder
    python scripts/recognize.py data/songs/mysong.mp3
    python scripts/recognize.py data/songs/mysong.mp3 --frames      # per 23 ms frame instead of per beat
    python scripts/recognize.py data/test_audio --method template   # Day 2 baseline

Methods:
    hmm       (default, Day 3-4) template scores smoothed with an HMM + Viterbi, one chord per beat
    template  (Day 2) best template per frame, optional --smooth median filter

For each file:
  * prints the chord timeline
  * writes <file>.pred.lab next to the audio
  * if a ground-truth <file>.lab exists, prints the accuracy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from chordscope.evaluate import score                      # noqa: E402
from chordscope.features import features_from_file          # noqa: E402
from chordscope.hmm import recognize_hmm                    # noqa: E402
from chordscope.labels import pretty, read_lab, write_lab   # noqa: E402
from chordscope.templates import recognize                  # noqa: E402

AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def print_timeline(segments, min_dur: float = 0.25) -> None:
    for s in segments:
        if s.duration >= min_dur:
            print(f"  {s.start:7.2f}s  {pretty(s.label):4s} ({s.duration:4.1f}s)")
    short = sum(1 for s in segments if s.duration < min_dur)
    if short:
        print(f"  ... plus {short} flickers shorter than {min_dur}s (hidden)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="audio files or folders")
    ap.add_argument("--method", choices=["hmm", "template"], default="hmm")
    ap.add_argument("--smooth", type=int, default=1,
                    help="template method only: median-filter width in frames (21 is about 0.5 s)")
    ap.add_argument("--frames", action="store_true",
                    help="hmm: decode per 23 ms frame instead of per beat")
    ap.add_argument("--p-stay", type=float, default=None,
                    help="hmm: probability of staying on the same chord (default 0.8 per beat, 0.99 per frame)")
    ap.add_argument("--beta", type=float, default=None,
                    help="hmm: emission sharpness (default 60 per beat, 20 per frame)")
    ap.add_argument("--key-penalty", type=float, default=1.0,
                    help="hmm: penalty for chords outside the detected key (0 = off)")
    ap.add_argument("--quiet", action="store_true", help="don't print the timeline")
    args = ap.parse_args()

    files: list[Path] = []
    for p in map(Path, args.paths):
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in AUDIO_EXT) if p.is_dir() else [p]

    results = []
    for f in files:
        print(f"\n== {f.name}")
        feats = features_from_file(f)
        if args.method == "template":
            rec = recognize(feats, median_frames=args.smooth)
        else:
            rec = recognize_hmm(feats, p_stay=args.p_stay, beta=args.beta, beats=not args.frames,
                                key_penalty=args.key_penalty)
            if rec.key:
                print(f"  key: {rec.key.name}")
        if not args.quiet:
            print_timeline(rec.segments)
        out = f.with_suffix(".pred.lab")
        write_lab(rec.segments, out)
        print(f"  wrote {out}")

        truth = f.with_suffix(".lab")
        if truth.exists():
            s = score(rec.segments, read_lab(truth))
            results.append((f.name, s))
            print(f"  score: {s}")

    if len(results) > 1:
        print("\n== summary")
        for name, s in results:
            print(f"  {name:28s} {s}")
        avg = sum(s.majmin for _, s in results) / len(results)
        print(f"  {'average majmin':28s} {avg:5.1%}")


if __name__ == "__main__":
    main()
