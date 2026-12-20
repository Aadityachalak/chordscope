"""
Capo suggestions.

Chords are detected at CONCERT PITCH (what actually sounds). The audio can't tell us whether the
guitarist used a capo, so we suggest one: with a capo on fret k, every chord shape you finger
sounds k semitones higher. So the shape to play = sounding chord moved DOWN k semitones.

Example: Boulevard of Broken Dreams sounds Fm - Ab - Eb - Bb (all barre chords).
Capo 1 -> shapes Em - G - D - A (all open chords). That's what most chord sheets say.

Each capo position gets a difficulty = time-weighted average difficulty of the shapes you'd play.
The easiest wins; ties go to the lower capo.
"""

from __future__ import annotations

from dataclasses import dataclass

from .labels import NO_CHORD, PITCH_CLASSES, Segment, pretty, root_index

# How hard each chord SHAPE is for a beginner-to-intermediate player (0 = easiest).
# Open-position shapes are easy; F and Bm are the classic "first barre" chords; anything else
# needs a full barre.
SHAPE_DIFFICULTY = {
    "C:maj": 0.0, "G:maj": 0.0, "D:maj": 0.0, "A:maj": 0.0, "E:maj": 0.0,
    "A:min": 0.0, "E:min": 0.0, "D:min": 0.0,
    "F:maj": 2.0, "B:min": 2.0,
}
BARRE = 3.0          # any shape not listed above
CAPO_COST = 0.15     # per fret: higher capos sound thinner and are a hassle, so a capo
                     # must remove real difficulty (C-G-Am-F stays capo 0, not capo 5 for one F)


def transpose(label: str, semitones: int) -> str:
    if label == NO_CHORD:
        return label
    root, qual = label.split(":")
    return f"{PITCH_CLASSES[(root_index(label) + semitones) % 12]}:{qual}"


@dataclass
class CapoOption:
    capo: int
    difficulty: float              # 0 = all open chords, 3 = all barre chords
    shapes: dict[str, str]         # sounding chord -> shape you play, e.g. "F:min" -> "E:min"

    def describe(self, max_chords: int = 6) -> str:
        where = "no capo" if self.capo == 0 else f"capo {self.capo}"
        pairs = ", ".join(f"{pretty(k)}->{pretty(v)}"
                          for k, v in list(self.shapes.items())[:max_chords] if k != v)
        return f"{where:7s} difficulty {self.difficulty:4.2f}" + (f"  ({pairs})" if pairs else "")


def suggest_capo(segments: list[Segment], max_capo: int = 7) -> list[CapoOption]:
    """Return every capo position 0..max_capo, easiest first."""
    dur: dict[str, float] = {}
    for s in segments:
        if s.label != NO_CHORD:
            dur[s.label] = dur.get(s.label, 0.0) + s.duration
    total = sum(dur.values()) or 1.0
    # order chords by how much they're played, for readable output
    chords = sorted(dur, key=lambda c: -dur[c])

    options = []
    for k in range(max_capo + 1):
        shapes = {c: transpose(c, -k) for c in chords}
        diff = sum(dur[c] * SHAPE_DIFFICULTY.get(shapes[c], BARRE) for c in chords) / total
        options.append(CapoOption(k, diff + CAPO_COST * k, shapes))
    return sorted(options, key=lambda o: o.difficulty)
