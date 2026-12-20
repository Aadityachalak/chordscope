"""Word-timing alignment: the logic around Whisper, tested with a stand-in model."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from chordscope import align  # noqa: E402
from chordscope.sheet import build_sheet  # noqa: E402


def line(start, end, text):
    words = text.split()
    step = (end - start) / len(words)
    return {"start": start, "end": end,
            "words": [{"text": w, "start": start + i * step, "end": start + (i + 1) * step, "p": 1.0}
                      for i, w in enumerate(words)]}


class FakeTokenizer:
    def encode(self, text):
        return list(range(len(text.split())))


class FakeModel:
    """Pretends every word is sung at the times in `plan` (song time), like Whisper's align would."""
    def __init__(self, plan):
        self.plan = plan
        self.feature_extractor = lambda chunk: np.zeros((80, max(1, len(chunk) // 160)))
        self.calls = []

    def encode(self, features):
        return features

    def find_alignment(self, tokenizer, tokens, enc, num_frames):
        ws = self.calls[-1]
        out = []
        for w, s, e in self.plan:
            if ws <= s < ws + align.WINDOW:
                out.append({"word": " " + w, "start": s - ws, "end": e - ws, "probability": 0.9})
        return [out]


def test_windows_group_lines_under_30s():
    lines = [line(10 + 6 * i, 14 + 6 * i, "a b c") for i in range(12)]
    wins = align._windows(lines, 120.0)
    assert [i for _, _, g in wins for i in g] == list(range(12))
    for ws, we, g in wins:
        assert we - ws <= align.WINDOW + 1e-6
        assert ws <= lines[g[0]]["start"]


def test_align_window_maps_words_by_position(monkeypatch):
    plan = [("hello", 10.2, 10.6), ("there", 11.4, 11.9), ("friend", 12.0, 12.8)]
    model = FakeModel(plan)
    orig = model.encode
    def enc(f):
        model.calls.append(9.5)
        return orig(f)
    model.encode = enc
    audio = np.zeros(int(20 * align.SR), dtype=np.float32)
    times = align._align_window(model, FakeTokenizer(), audio, 9.5, 15.0, ["hello", "there", "friend"])
    assert [round(t[0], 2) for t in times] == [10.2, 11.4, 12.0]


def test_stretched_word_after_a_pause_is_shortened():
    times = [(10.0, 13.0, .9), (13.1, 13.4, .9), (13.4, 13.7, .9), (13.7, 14.0, .9)]
    fixed = align._fix_stretched(times)
    assert fixed[0][0] > 12.0 and fixed[0][1] == 13.0
    assert fixed[1:] == times[1:]


def test_first_word_cannot_start_long_before_its_line():
    ln = line(20.0, 23.0, "one two three")
    t = [(18.5, 20.4, .9), (20.5, 21.0, .9), (21.0, 22.0, .9)]
    s = align._anchor_first(ln, t)[0][0]
    assert 19.6 <= s <= 20.0


def test_bad_alignment_keeps_the_estimate():
    ln = line(20.0, 23.0, "one two three")
    assert align._reject_reason(ln, [(25.0, 25.5, .9), (25.5, 26, .9), (26, 26.5, .9)]) == "far from line time"
    assert align._reject_reason(ln, [(20.0, 20.5, .9), (19.0, 19.5, .9), (21, 21.5, .9)]) == "out of order"
    assert align._reject_reason(ln, [(20.0, 20.01, .9), (20.01, 20.02, .9), (20.02, 20.03, .9)]) == "squashed"
    assert align._reject_reason(ln, [(20.0, 20.4, .9), (20.5, 21, .9), (21.2, 22, .9)]) is None


def test_lines_stay_in_order_after_mixing():
    lines = [line(10, 12, "a b"), line(11.5, 14, "c d")]
    align._make_monotonic(lines)
    starts = [w["start"] for ln in lines for w in ln["words"]]
    assert starts == sorted(starts)


def test_chord_struck_just_before_a_word_goes_on_that_word():
    ln = {"start": 10.0, "end": 12.0, "words": [
        {"text": "hold", "start": 10.0, "end": 11.0, "p": 1}, {"text": "on", "start": 11.0, "end": 12.0, "p": 1}]}
    chords = [{"label": "C:maj", "start": 9.0, "end": 10.9}, {"label": "G:maj", "start": 10.9, "end": 13.0}]
    sheet = build_sheet(chords, [ln], tempo=120, duration=14)
    words = next(b for b in sheet if b["type"] == "line")["words"]
    assert [c["label"] for c in words[1]["chords"]] == ["G:maj"]
