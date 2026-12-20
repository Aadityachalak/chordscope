"""
Chord-label helpers.

Labels follow the MIREX / mir_eval convention used in .lab files:
    "C:maj", "A:min", "F#:maj", "N" (no chord)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Flats people write in chord sheets -> the sharp spelling we use internally.
_ENHARMONIC = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#", "Cb": "B", "Fb": "E"}

NO_CHORD = "N"


@dataclass
class Segment:
    start: float  # seconds
    end: float    # seconds
    label: str

    @property
    def duration(self) -> float:
        return self.end - self.start


def root_index(label: str) -> int:
    """'A:min' -> 9."""
    root = label.split(":")[0]
    root = _ENHARMONIC.get(root, root)
    return PITCH_CLASSES.index(root)


def pretty(label: str) -> str:
    """'A:min' -> 'Am', 'C:maj' -> 'C', 'N' -> '-'. For display only."""
    if label == NO_CHORD:
        return "-"
    root, qual = label.split(":")
    return root + ("m" if qual == "min" else "")


def read_lab(path: str | Path) -> list[Segment]:
    segs = []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 3:
            segs.append(Segment(float(parts[0]), float(parts[1]), parts[2]))
    return segs


def write_lab(segments: list[Segment], path: str | Path) -> None:
    with open(path, "w") as f:
        for s in segments:
            f.write(f"{s.start:.3f}\t{s.end:.3f}\t{s.label}\n")


def frames_to_segments(frame_labels: list[str], frame_times, end_time: float) -> list[Segment]:
    """Merge runs of identical per-frame labels into segments."""
    segs: list[Segment] = []
    for i, lab in enumerate(frame_labels):
        t = float(frame_times[i])
        if segs and segs[-1].label == lab:
            continue
        if segs:
            segs[-1].end = t
        segs.append(Segment(t, end_time, lab))
    if segs:
        segs[-1].end = end_time
    return segs
