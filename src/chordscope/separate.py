"""
Source separation with Demucs (Day 4).

Demucs splits a song into 4 stems: drums, bass, vocals, other (guitars, keys, everything else).
Why it might help chords: the BASS stem's overtones made A minor look like A major (Day 2), and
drums/vocals add energy that isn't part of the chord. Analysing only "other" removes all of that.
Why it might hurt: the bass usually plays the chord's root, which is useful information.
So we measure both (see notebooks/day4_real_songs.ipynb).

Demucs is a ~80 MB neural network; the first run downloads it. On a laptop CPU expect about
1-3 minutes per song. Results are cached in data/stems/, so each song is separated only once.

Install (in the .venv):  pip install torch torchaudio demucs
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

STEMS = ("drums", "bass", "other", "vocals")
MODEL = "htdemucs"
REPO_ROOT = Path(__file__).resolve().parents[2]
STEMS_DIR = REPO_ROOT / "data" / "stems"


def stem_paths(audio_path: str | Path, out_dir: Path = STEMS_DIR, model: str = MODEL) -> dict[str, Path]:
    """Where Demucs puts the stems for this file: data/stems/htdemucs/<song name>/<stem>.wav"""
    track = Path(audio_path).stem
    return {s: out_dir / model / track / f"{s}.wav" for s in STEMS}


def has_stems(audio_path, out_dir: Path = STEMS_DIR, model: str = MODEL) -> bool:
    return all(p.exists() for p in stem_paths(audio_path, out_dir, model).values())


def separate(audio_path: str | Path, out_dir: Path = STEMS_DIR, model: str = MODEL,
             device: str | None = None, force: bool = False) -> dict[str, Path]:
    """Run Demucs on one file (skipped if the stems already exist). Returns {stem: path}."""
    audio_path = Path(audio_path)
    paths = stem_paths(audio_path, out_dir, model)
    if has_stems(audio_path, out_dir, model) and not force:
        return paths
    cmd = [sys.executable, "-m", "demucs", "-n", model, "-o", str(out_dir), str(audio_path)]
    if device:
        cmd += ["-d", device]
    print("running:", " ".join(f'"{c}"' if " " in c else c for c in cmd), flush=True)
    subprocess.run(cmd, check=True)
    missing = [s for s, p in paths.items() if not p.exists()]
    if missing:
        raise RuntimeError(f"Demucs finished but these stems are missing: {missing} (looked in {paths['other'].parent})")
    return paths


def load_mix(audio_path, stems: tuple[str, ...], sr: int, weights: dict[str, float] | None = None,
             out_dir: Path = STEMS_DIR, model: str = MODEL) -> np.ndarray:
    """Load and sum the chosen stems (mono, resampled to sr). E.g. stems=("other", "bass")."""
    import librosa

    weights = weights or {}
    paths = stem_paths(audio_path, out_dir, model)
    mix = None
    for s in stems:
        y, _ = librosa.load(paths[s], sr=sr, mono=True)
        y = y * weights.get(s, 1.0)
        mix = y if mix is None else mix[: len(y)] + y[: len(mix)]
    return mix
