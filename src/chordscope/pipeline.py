"""
analyze(path) -> everything the app needs about one song, as a JSON-ready dict (Day 4).

This is the single entry point the backend (Day 5) will call:

    from chordscope.pipeline import analyze
    result = analyze("data/songs/boulevard.mp3")
    result["key"], result["chords"], result["capo"]

Results are cached in data/cache/ by (file contents + settings), so a song is only analysed
once. Change a setting and it re-analyses.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .capo import suggest_capo
from .features import SR, compute_features, load_audio
from .hmm import recognize_hmm
from .labels import NO_CHORD, pretty

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "data" / "cache"
FORMAT_VERSION = 1

# Which audio to analyse by default: None = full mix, or a tuple of Demucs stems.
# Day 4 comparison on 3 real songs (% of time on chord-sheet chords):
#   full mix 95.2 | other 98.0 | other+bass 97.8 | no vocals 96.0
# "other" (guitars/keys without drums, bass, vocals) won and also flickered least.
# Cost: Demucs takes ~15 min per song on a laptop CPU (once; stems are cached).
DEFAULT_STEMS: tuple[str, ...] | None = ("other",)


def demucs_available() -> bool:
    import importlib.util
    return importlib.util.find_spec("demucs") is not None


def _file_hash(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def analyze(path: str | Path, stems: tuple[str, ...] | None | str = "default", beats: bool = True,
            key_penalty: float = 1.0, use_cache: bool = True, verbose: bool = False,
            progress=None, stems_dir: Path | None = None) -> dict:
    """
    path:   audio file (mp3/wav/...)
    stems:  "default" = DEFAULT_STEMS. None = analyse the full mix. Or a tuple of Demucs stems
            to analyse instead, e.g. ("other",) or ("other", "bass"). Runs Demucs if needed.
    beats / key_penalty: passed to recognize_hmm (see hmm.py).
    progress: optional callback(stage: str), called with "separating", "analysing", "done".
    stems_dir: where Demucs stems live (default data/stems). The server gives each song its own.
    """
    path = Path(path)
    if stems == "default":
        stems = DEFAULT_STEMS
    report = progress or (lambda stage: None)
    settings = {"stems": list(stems) if stems else None, "beats": beats,
                "key_penalty": key_penalty, "version": FORMAT_VERSION}
    key = _file_hash(path) + "_" + hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]
    cache_file = CACHE_DIR / f"{key}.json"
    if use_cache and cache_file.exists():
        return json.loads(cache_file.read_text())

    t0 = time.time()
    if stems:
        from .separate import STEMS_DIR, load_mix, separate
        out = stems_dir or STEMS_DIR
        report("separating")
        separate(path, out_dir=out)
        report("analysing")
        y, sr = load_mix(path, stems, SR, out_dir=out), SR
    else:
        report("analysing")
        y, sr = load_audio(path)
    feats = compute_features(y, sr)
    rec = recognize_hmm(feats, beats=beats, key_penalty=key_penalty)

    beat_times = [round(float(t), 3) for t in rec.times] if beats else []
    tempo = float(60.0 / np.median(np.diff(rec.times))) if beats and len(rec.times) > 2 else None
    capo = suggest_capo(rec.segments)

    result = {
        "version": FORMAT_VERSION,
        "source": path.name,
        "duration": round(feats.duration, 3),
        "tempo": round(tempo, 1) if tempo else None,
        "key": {"name": rec.key.name, "tonic": rec.key.tonic, "mode": rec.key.mode} if rec.key else None,
        "settings": settings,
        "beats": beat_times,
        "chords": [
            {"start": round(s.start, 3), "end": round(s.end, 3), "label": s.label, "name": pretty(s.label)}
            for s in rec.segments
        ],
        "capo": [
            {"capo": o.capo, "difficulty": round(o.difficulty, 3),
             "shapes": {pretty(k): pretty(v) for k, v in o.shapes.items()}}
            for o in capo[:3]
        ],
        "analysis_seconds": round(time.time() - t0, 1),
    }
    if verbose:
        print(f"analysed {path.name} in {result['analysis_seconds']}s")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(result, indent=1))
    report("done")
    return result


def chord_sheet(result: dict, capo: int | None = None, per_line: int = 8) -> str:
    """
    Human-readable chord sheet. Chords shorter than half a beat are dropped.
    capo: show the SHAPES to play with this capo (default: the suggested one).
    """
    best = result["capo"][0]
    if capo is None:
        capo = best["capo"]
    shift = next((o["shapes"] for o in result["capo"] if o["capo"] == capo), None)
    lines = [
        f"{result['source']}",
        f"key: {result['key']['name'] if result['key'] else '?'}   tempo: {result['tempo'] or '?'} bpm   "
        f"length: {int(result['duration'] // 60)}:{int(result['duration'] % 60):02d}",
        f"suggested: {'no capo' if best['capo'] == 0 else 'capo ' + str(best['capo'])}"
        + (f"   (showing capo {capo} shapes)" if capo else "   (showing chords as they sound)"),
        "",
    ]
    min_len = 0.5 * 60 / result["tempo"] if result["tempo"] else 0.3
    chords = [c for c in result["chords"] if c["end"] - c["start"] >= min_len and c["label"] != NO_CHORD]
    merged = []
    for c in chords:  # dropping short chords can leave neighbours with the same name
        if merged and merged[-1]["name"] == c["name"]:
            merged[-1] = {**merged[-1], "end": c["end"]}
        else:
            merged.append(dict(c))
    for i in range(0, len(merged), per_line):
        row = merged[i:i + per_line]
        t = row[0]["start"]
        names = [(shift or {}).get(c["name"], c["name"]) if capo else c["name"] for c in row]
        lines.append(f"{int(t // 60)}:{int(t % 60):02d}  " + "  ".join(f"{n:4s}" for n in names))
    return "\n".join(lines)
