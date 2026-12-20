"""
Split songs into stems (drums, bass, other, vocals) with Demucs, and compare chord recognition
on the full mix vs on stems (Day 4).

One-time install, in the .venv (about 1 GB download, CPU-only is fine):
    pip install torch torchaudio demucs

Usage (repo root, .venv active):
    python scripts/separate.py data/songs            # separate every song (cached in data/stems/)
    python scripts/separate.py data/songs --compare  # also print the full-mix vs stems comparison

The first run downloads the Demucs model (~80 MB). Expect 1-3 minutes per song on a laptop CPU.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from chordscope.separate import has_stems, separate  # noqa: E402

AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
OPTIONS = {
    "full mix": None,
    "other": ("other",),
    "other + bass": ("other", "bass"),
    "no vocals": ("drums", "bass", "other"),
}


def compare(files: list[Path]) -> None:
    from chordscope.evaluate import find_reference, load_references, vocabulary_score
    from chordscope.labels import Segment
    from chordscope.pipeline import REPO_ROOT, analyze

    refs_file = REPO_ROOT / "data" / "songs" / "reference_chords.json"
    refs = load_references(refs_file) if refs_file.exists() else []
    print("\nscore = % of time on chords from the published chord sheet (higher is better)")
    print(f"{'song':32s}" + "".join(f"{k:>16s}" for k in OPTIONS))
    totals = {k: [] for k in OPTIONS}
    for f in files:
        ref = find_reference(f, refs)
        row = []
        for name, stems in OPTIONS.items():
            r = analyze(f, stems=stems)
            segs = [Segment(c["start"], c["end"], c["label"]) for c in r["chords"]]
            if ref:
                v = vocabulary_score(segs, set(ref["chords"]))
                totals[name].append(v)
                row.append(f"{v:6.1%} {len(segs):4d}seg")
            else:
                row.append(f"  ?   {len(segs):4d}seg")
        print(f"{f.stem[:32]:32s}" + "".join(f"{x:>16s}" for x in row))
    if any(totals.values()):
        print(f"{'AVERAGE':32s}" + "".join(
            f"{(sum(v) / len(v) if v else 0):>12.1%}    " for v in totals.values()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    args = ap.parse_args()

    files: list[Path] = []
    for p in map(Path, args.paths):
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in AUDIO_EXT) if p.is_dir() else [p]

    for i, f in enumerate(files, 1):
        if has_stems(f):
            print(f"[{i}/{len(files)}] {f.name}: stems already exist, skipping")
            continue
        t = time.time()
        print(f"[{i}/{len(files)}] separating {f.name} ...")
        separate(f, device=args.device)
        print(f"    done in {time.time() - t:.0f}s")

    if args.compare:
        compare(files)


if __name__ == "__main__":
    main()
