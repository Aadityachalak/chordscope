"""
Scoring predictions against ground-truth .lab files with mir_eval, the standard library
used in MIREX chord-recognition benchmarks.
"""

from __future__ import annotations

from dataclasses import dataclass

import mir_eval
import numpy as np

from .labels import Segment


@dataclass
class Score:
    majmin: float          # % of time the major/minor chord is right (main metric)
    root: float            # % of time just the root note is right
    n_pred_segments: int   # how many chord changes we predicted
    n_true_segments: int   # how many there really are (flicker shows up as pred >> true)

    def __str__(self) -> str:
        return (f"majmin {self.majmin:5.1%}  root {self.root:5.1%}  "
                f"segments {self.n_pred_segments} predicted vs {self.n_true_segments} true")


def _to_arrays(segs: list[Segment]):
    intervals = np.array([[s.start, s.end] for s in segs])
    labels = [s.label for s in segs]
    return intervals, labels


def score(pred: list[Segment], truth: list[Segment]) -> Score:
    ref_i, ref_l = _to_arrays(truth)
    est_i, est_l = _to_arrays(pred)
    # Make the prediction span exactly the reference time range, as mir_eval expects.
    est_i, est_l = mir_eval.util.adjust_intervals(
        est_i, est_l, ref_i.min(), ref_i.max(),
        mir_eval.chord.NO_CHORD, mir_eval.chord.NO_CHORD)
    merged_i, ref_m, est_m = mir_eval.util.merge_labeled_intervals(ref_i, ref_l, est_i, est_l)
    durations = mir_eval.util.intervals_to_durations(merged_i)

    majmin = mir_eval.chord.weighted_accuracy(mir_eval.chord.majmin(ref_m, est_m), durations)
    root = mir_eval.chord.weighted_accuracy(mir_eval.chord.root(ref_m, est_m), durations)
    return Score(majmin, root, len(pred), len(truth))


# --------------------------------------------------------------------------------------
# Real songs (Day 4): no timed ground truth, only the set of chords from chord sheets.
# --------------------------------------------------------------------------------------
def vocabulary_score(pred: list[Segment], reference_chords: set[str]) -> float:
    """
    Fraction of time spent on chords that appear in the song's published chord list
    ("N" counts as fine). A weaker check than majmin: it can't tell if a correct chord is at the
    wrong time. But it catches wrong keys, major/minor mix-ups and noise chords.
    """
    total = sum(s.duration for s in pred) or 1.0
    ok = sum(s.duration for s in pred if s.label in reference_chords or s.label == "N")
    return ok / total


def load_references(path) -> list[dict]:
    import json
    from pathlib import Path
    return json.loads(Path(path).read_text())["songs"]


def find_reference(audio_path, references: list[dict]) -> dict | None:
    from pathlib import Path
    name = Path(audio_path).name.lower()
    return next((r for r in references if r["match"].lower() in name), None)
