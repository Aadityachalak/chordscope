"""Tests for lyrics line-splitting/filtering and chord-over-lyrics alignment. Run: python -m pytest tests -q"""

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from chordscope.labels import pretty  # noqa: E402
from chordscope.lyrics import _clean_segments, _drop_loops, retime_line, words_to_lines  # noqa: E402
from chordscope.sheet import build_sheet, clean_chords, sheet_text  # noqa: E402


def words_at(text, t0, dt=0.4):
    return [{"text": w, "start": t0 + i * dt, "end": t0 + i * dt + dt * 0.9, "p": 0.9}
            for i, w in enumerate(text.split())]


def chord(label, s, e):
    return {"label": label, "start": s, "end": e}


# ---------------------------------------------------------------- lyrics helpers
def test_lines_split_on_pauses():
    words = words_at("one two three", 0) + words_at("four five", 5)
    lines = words_to_lines(words)
    assert [len(ln["words"]) for ln in lines] == [3, 2]
    assert lines[1]["start"] == 5


def test_lines_split_long_runs():
    lines = words_to_lines(words_at(" ".join(["la"] * 30), 0, dt=0.2))
    assert all(len(ln["words"]) <= 12 for ln in lines)


def test_hallucinations_dropped():
    def seg(text, words, no_speech=0.1, logprob=-0.3, comp=1.2):
        ws = [SimpleNamespace(word=" " + w, start=i, end=i + 0.5, probability=0.9) for i, w in enumerate(words)]
        return SimpleNamespace(text=text, words=ws, no_speech_prob=no_speech, avg_logprob=logprob,
                               compression_ratio=comp)
    segs = [seg("Hello there", ["Hello", "there"]),
            seg("Thank you for watching!", ["Thank", "you", "for", "watching!"]),
            seg("mumble", ["mumble"], no_speech=0.9, logprob=-1.5),
            seg("la la la la la la la", ["la"] * 7, comp=3.0)]
    assert [w["text"] for w in _clean_segments(segs)] == ["Hello", "there"]


def test_repetition_loop_trimmed_but_chorus_kept():
    line = lambda t0: {"start": t0, "end": t0 + 1, "words": words_at("same words here", t0)}
    out = _drop_loops([line(0), line(2), line(4), line(6)])
    assert len(out) == 2


def test_retime_line_spans_whole_line():
    ws = retime_line(10.0, 12.0, "a beautiful day")
    assert ws[0]["start"] == 10.0 and ws[-1]["end"] == 12.0
    assert (ws[1]["end"] - ws[1]["start"]) > (ws[0]["end"] - ws[0]["start"])  # longer word, more time


# ---------------------------------------------------------------- alignment
def test_chord_goes_on_word_being_sung():
    lines = words_to_lines(words_at("row row row your boat", 4.0))
    chords = [chord("C:maj", 0, 5.15), chord("G:maj", 5.15, 8)]
    blocks = build_sheet(chords, lines, tempo=100, duration=8)
    line = next(b for b in blocks if b["type"] == "line")
    placed = {w["text"] + str(i): [c["label"] for c in w["chords"]] for i, w in enumerate(line["words"])}
    assert placed["your3"] == ["G:maj"]
    assert line["carry"] == "C:maj"          # C started in the intro and is still ringing


def test_change_just_before_line_goes_on_first_word():
    lines = words_to_lines(words_at("gently down the stream", 8.0))
    blocks = build_sheet([chord("C:maj", 0, 7.6), chord("F:maj", 7.6, 10)], lines, tempo=100, duration=10)
    line = next(b for b in blocks if b["type"] == "line")
    assert [c["label"] for c in line["words"][0]["chords"]] == ["F:maj"] and line["carry"] is None


def test_intro_instrumental_outro():
    lines = words_to_lines(words_at("a b c", 10) + words_at("d e f", 30))
    chords = [chord("C:maj", 0, 5), chord("G:maj", 5, 11), chord("F:maj", 20, 29.5),
              chord("C:maj", 29.5, 32), chord("A:min", 35, 40)]
    blocks = build_sheet(chords, lines, tempo=100, duration=40)
    assert [b["type"] for b in blocks] == ["inst", "line", "inst", "line", "inst"]
    assert [b["label"] for b in blocks if b["type"] == "inst"] == ["Intro", "Instrumental", "Outro"]
    long_intro = build_sheet([chord(l, s, s + 2) for l, s in zip(["C:maj", "G:maj"] * 10, range(0, 40, 2))],
                             words_to_lines(words_at("a b c", 41)), tempo=120, duration=45)
    intro_rows = [b for b in long_intro if b["type"] == "inst" and b["start"] < 40]
    assert len(intro_rows) == 5 and intro_rows[0]["label"] == "Intro" and intro_rows[1]["label"] is None
    assert [c["label"] for c in blocks[0]["chords"]] == ["C:maj", "G:maj"]


def test_every_chord_appears_exactly_once():
    lines = words_to_lines(words_at("a b c d e f g h", 2, dt=0.6) + words_at("i j k l", 12))
    chords = [chord(l, s, s + 1.5) for l, s in zip(["C:maj", "G:maj", "A:min", "F:maj"] * 5, range(0, 30, 1))]
    clean = clean_chords(chords, 100)
    blocks = build_sheet(chords, lines, tempo=100, duration=30)
    placed = [c["start"] for b in blocks for c in (b["chords"] if b["type"] == "inst"
                                                   else [c for w in b["words"] for c in w["chords"]])]
    assert sorted(placed) == [c["start"] for c in clean]


def test_short_chords_and_no_chord_dropped():
    out = clean_chords([chord("C:maj", 0, 2), chord("N", 2, 3), chord("D:min", 3, 3.1), chord("C:maj", 3.1, 5)], 100)
    assert out == [chord("C:maj", 0, 5)]


def test_no_lyrics_gives_chord_chart_rows():
    blocks = build_sheet([chord("C:maj", 0, 2), chord("G:maj", 2, 4)], [], tempo=100, duration=4)
    assert len(blocks) == 1 and blocks[0]["type"] == "inst"
    # 60 s at 120 bpm, a chord per bar (2 s): 4-bar rows (8 s) -> 8 rows, none longer than 4 chords
    many = [chord(l, s, s + 2) for l, s in zip(["C:maj", "G:maj", "A:min", "F:maj"] * 8, range(0, 64, 2))]
    rows = build_sheet(many, [], tempo=120, duration=64)
    assert len(rows) == 8 and all(len(r["chords"]) == 4 for r in rows)
    assert rows[0]["label"] is None and rows[1]["start"] == 8


def test_text_rendering():
    lines = words_to_lines(words_at("row row row your boat", 4.0))
    txt = sheet_text(build_sheet([chord("C:maj", 3.9, 5.15), chord("G:maj", 5.15, 8)], lines, 100, 8), pretty)
    chord_row, word_row = txt.splitlines()
    assert word_row.startswith("row") and chord_row.startswith("C")
    assert chord_row.index("G") == word_row.index("your")
