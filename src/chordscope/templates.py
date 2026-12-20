"""
Day 2: chord recognition by template matching.

Idea
----
Every major chord is the same pattern of intervals (root, +4, +7 semitones); every minor
chord is (root, +3, +7). So build a 12-D "ideal" chroma vector for each of the
24 major/minor chords, then for every frame of real chroma pick the template it is most
similar to (cosine similarity = angle between the two vectors, ignoring loudness).

Known weaknesses (which Day 3 fixes):
  * Decisions are made frame by frame (~23 ms) with no memory, so the output flickers
    between related chords (C <-> Am share two notes, C <-> Em share two notes).
  * Overtones: a note also sounds at a fifth and a major third above (its 3rd and 5th
    harmonics), which makes minor chords look major. Harmonic-aware templates help.
  * A loud bass note's overtones can still outweigh the guitar (see hard_ballad clip).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import Features
from .labels import NO_CHORD, PITCH_CLASSES, Segment, frames_to_segments

QUALITIES = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
}


@dataclass
class TemplateSet:
    labels: list[str]      # 24 chord labels, e.g. "C:maj"
    matrix: np.ndarray     # [24, 12], rows L2-normalised


# Where the first 6 harmonics of a note land, in semitones above it (mod 12).
# Harmonic h has frequency h * f0:  1 -> unison, 2 -> octave, 3 -> octave + fifth (7),
# 4 -> two octaves, 5 -> two octaves + MAJOR THIRD (4), 6 -> two octaves + fifth.
HARMONIC_OFFSETS = [0, 0, 7, 0, 4, 7]


def build_templates(n_harmonics: int = 6, decay: float = 0.6) -> TemplateSet:
    """
    n_harmonics=1 gives plain binary templates: 1 on each chord tone, 0 elsewhere.

    n_harmonics>1 also adds each chord tone's overtones, harmonic h weighted decay**(h-1).
    Why it matters: the 5th harmonic of E is G#, so a strummed E minor (three E strings!)
    has a lot of G# energy and a binary template calls it E MAJOR. Templates that expect
    those overtones fix much of this. On the test clips: binary 89.3% -> harmonic 92.0%.
    """
    labels, rows = [], []
    for qual, intervals in QUALITIES.items():
        for r in range(12):
            v = np.zeros(12)
            for iv in intervals:
                for h in range(n_harmonics):
                    v[(r + iv + HARMONIC_OFFSETS[h]) % 12] += decay ** h
            rows.append(v / np.linalg.norm(v))
            labels.append(f"{PITCH_CLASSES[r]}:{qual}")
    return TemplateSet(labels, np.array(rows))


def similarity(chroma: np.ndarray, templates: TemplateSet) -> np.ndarray:
    """Cosine similarity of every frame to every template. Returns [24, frames]."""
    norms = np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-9
    return templates.matrix @ (chroma / norms)


@dataclass
class Recognition:
    segments: list[Segment]
    frame_labels: list[str]
    scores: np.ndarray          # [24, frames] similarity
    templates: TemplateSet


def recognize(
    feats: Features,
    templates: TemplateSet | None = None,
    silence_db: float = -40.0,
    min_score: float = 0.5,
    median_frames: int = 1,
) -> Recognition:
    """
    Label every frame with the best-matching chord.

    silence_db:    frames quieter than this (relative to the loudest frame) become "N".
    min_score:     frames whose best cosine similarity is below this become "N".
    median_frames: >1 smooths the chroma over time with a median filter before matching.
                   This is a cheap fix for flicker; Day 3 replaces it with an HMM.
    """
    templates = templates or build_templates()
    chroma = feats.chroma
    if median_frames > 1:
        from scipy.ndimage import median_filter
        chroma = median_filter(chroma, size=(1, median_frames), mode="nearest")

    scores = similarity(chroma, templates)
    best = scores.argmax(axis=0)
    best_score = scores.max(axis=0)

    loud_db = 20 * np.log10(feats.rms / (feats.rms.max() + 1e-9) + 1e-9)
    frame_labels = [
        NO_CHORD if (loud_db[i] < silence_db or best_score[i] < min_score) else templates.labels[b]
        for i, b in enumerate(best)
    ]
    segments = frames_to_segments(frame_labels, feats.times, feats.duration)
    return Recognition(segments, frame_labels, scores, templates)
