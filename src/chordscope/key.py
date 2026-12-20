"""
Key estimation and the chords that belong to a key.

Why: a song in C major mostly uses C, Dm, Em, F, G, Am. If the audio is ambiguous between
A minor and A major (bass overtones add a C#, see Day 2), knowing the key tips it to A minor.

Two methods:

1. estimate_key (profiles): Krumhansl-Kessler key profiles. Listeners rated how well each of the 12 pitch classes
"fits" a key; those ratings form a 12-D profile. Correlate the song's average chroma with the
profile rotated to each of the 24 keys and take the best match.
   Weakness (found on real songs, Day 4): songs that sit on the V chord a lot (D-A-D-A in
   Summer of '69) get detected in the key of V (A major instead of D major).

2. key_from_chords (default since Day 4): run the recognizer once WITHOUT a key prior, then
   pick the key whose chords cover the most time, plus a bonus for time on the home chord.
   It was correct on all 3 real test songs, where the profile method got 1 of 3.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .labels import PITCH_CLASSES

# Krumhansl & Kessler (1982), index 0 = tonic.
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

# Triads built on each degree of the major scale: (semitones above tonic, quality).
_MAJOR_SCALE_TRIADS = [(0, "maj"), (2, "min"), (4, "min"), (5, "maj"), (7, "maj"), (9, "min")]
# (the diminished vii chord is left out: we only model major/minor chords)


@dataclass
class Key:
    tonic: int        # pitch class 0-11
    mode: str         # "maj" or "min"
    confidence: float  # correlation with the profile, -1..1

    @property
    def name(self) -> str:
        return f"{PITCH_CLASSES[self.tonic]} {'major' if self.mode == 'maj' else 'minor'}"

    def chords(self, borrowed: bool = True) -> set[str]:
        """
        Major/minor chords that belong to this key.
        borrowed=False leaves out the minor-key IV major. Use that when *choosing* a key, so
        minor keys (8 chords) don't beat major keys (6 chords) just by having more chords.
        """
        # A minor key uses the same notes as its relative major (3 semitones up)...
        rel_major = self.tonic if self.mode == "maj" else (self.tonic + 3) % 12
        out = {f"{PITCH_CLASSES[(rel_major + d) % 12]}:{q}" for d, q in _MAJOR_SCALE_TRIADS}
        # ...plus two major chords minor-key songs use constantly:
        #   V major  (E major in A minor; "harmonic minor")
        #   IV major (D major in A minor; "dorian"). Found on Boulevard of Broken Dreams (Day 4):
        #   F minor, but the IV chord is Bb MAJOR; without this the key prior turned it into Bbm.
        if self.mode == "min":
            out.add(f"{PITCH_CLASSES[(self.tonic + 7) % 12]}:maj")
            if borrowed:
                out.add(f"{PITCH_CLASSES[(self.tonic + 5) % 12]}:maj")
        return out


def estimate_key(chroma: np.ndarray) -> Key:
    avg = chroma.mean(axis=1)
    best = Key(0, "maj", -2.0)
    for mode, prof in (("maj", MAJOR_PROFILE), ("min", MINOR_PROFILE)):
        for tonic in range(12):
            c = float(np.corrcoef(avg, np.roll(prof, tonic))[0, 1])
            if c > best.confidence:
                best = Key(tonic, mode, c)
    return best


def key_from_chords(segments, tonic_weight: float = 0.5) -> Key:
    """
    segments: chord segments from a first pass with no key prior.
    Score of a key = seconds spent on chords that belong to it
                     + tonic_weight * seconds spent on its home chord (C for C major).
    Relative keys (C major / A minor) share chords; the tonic bonus breaks the tie.
    """
    dur: dict[str, float] = {}
    for s in segments:
        dur[s.label] = dur.get(s.label, 0.0) + s.duration
    total = sum(dur.values()) or 1.0
    best, best_score = Key(0, "maj", 0.0), -1.0
    for mode in ("maj", "min"):
        for tonic in range(12):
            k = Key(tonic, mode, 0.0)
            in_key = k.chords(borrowed=False)
            sc = sum(d for lab, d in dur.items() if lab in in_key)
            sc += tonic_weight * dur.get(f"{PITCH_CLASSES[tonic]}:{mode}", 0.0)
            if sc > best_score:
                best, best_score = k, sc
    best.confidence = best_score / (total * (1 + tonic_weight))
    return best
