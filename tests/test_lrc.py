"""Tests for LRCLIB lyrics: LRC parsing, matching, offset fitting and plain-text spreading."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from chordscope import lrc  # noqa: E402

LRC = """[ar: Someone]
[00:00.00]
[00:12.50] first line of the song here
[00:16.80] second one follows close behind
[00:21.00]
[00:30.20] after a break we sing again
[01:10.00][01:40.00] chorus line repeated
"""


def test_parse_lrc_lines_and_repeats():
    lines = lrc.parse_lrc(LRC, 120)
    texts = [" ".join(w["text"] for w in ln["words"]) for ln in lines]
    assert texts == ["first line of the song here", "second one follows close behind",
                     "after a break we sing again", "chorus line repeated", "chorus line repeated"]
    assert lines[0]["start"] == 12.5 and lines[0]["end"] <= 16.8
    assert lines[1]["end"] <= 21.0                      # a blank timestamp ends the line
    assert lines[3]["start"] == 70.0 and lines[4]["start"] == 100.0
    assert lrc.is_lrc(LRC) and not lrc.is_lrc("just\nplain\nwords")


def test_word_level_tags_are_stripped():
    lines = lrc.parse_lrc("[00:01.00] <00:01.00>hello <00:01.50>world\n[00:03.00] next\n[00:05.00] x")
    assert [w["text"] for w in lines[0]["words"]] == ["hello", "world"]


def test_offset_found_from_vocal_activity():
    lines = lrc.parse_lrc(LRC, 120)
    fps, n = 10, 1300
    rng = np.random.default_rng(0)
    for true_shift in (7.3, -4.0, 0.0):
        act = lrc._line_mask(lines, n, fps, true_shift) * 0.9 + rng.random(n) * 0.15
        shift, _ = lrc.estimate_offset(lines, act, fps)
        assert abs(shift - true_shift) <= 0.2


def test_spread_plain_follows_singing_and_skips_section_labels():
    lines = lrc.parse_lrc(LRC, 120)
    act = lrc._line_mask(lines, 1300, 10)
    out = lrc.spread_plain("[Verse]\nhello there\nsecond line is a longer one\n(Chorus)\nthird", act, 130)
    assert [len(ln["words"]) for ln in out] == [2, 6, 1]
    for ln in out:                                     # every line starts while someone sings
        assert act[int(ln["start"] * 10)] > 0
        assert ln["end"] - ln["start"] < 6


def test_find_lyrics_prefers_close_title_and_length(monkeypatch):
    calls = []
    recs = [
        {"id": 1, "trackName": "Give Me Some Sunshine (Remix)", "artistName": "DJ", "duration": 300, "syncedLyrics": "[00:01.00] x", "plainLyrics": "x"},
        {"id": 2, "trackName": "Give Me Some Sunshine", "artistName": "Suraj Jagan", "duration": 246, "syncedLyrics": "[00:01.00] y", "plainLyrics": "y"},
        {"id": 3, "trackName": "Something Else", "artistName": "Other", "duration": 245, "syncedLyrics": "[00:01.00] z", "plainLyrics": "z"},
    ]

    def fake_get(path, params, timeout=10.0):
        calls.append((path, dict(params)))
        if path == "get":
            return None                                # exact match fails ("3 Idiots" is a film)
        return recs if "artist_name" not in params or not params["artist_name"] else []

    monkeypatch.setattr(lrc, "_get", fake_get)
    monkeypatch.setattr(lrc.time, "sleep", lambda s: None)
    best = lrc.find_lyrics("Give Me Some Sunshine", "3 Idiots", 245)
    assert best["id"] == 2
    assert [c[0] for c in calls] == ["get", "search", "search"]


def test_find_lyrics_rejects_wrong_song(monkeypatch):
    monkeypatch.setattr(lrc, "_get", lambda path, params, timeout=10.0: None if path == "get" else
                        [{"id": 9, "trackName": "Totally Different", "artistName": "X", "duration": 200,
                          "syncedLyrics": "[00:01.00] a", "plainLyrics": "a"}])
    monkeypatch.setattr(lrc.time, "sleep", lambda s: None)
    assert lrc.find_lyrics("Boulevard of Broken Dreams", "Green Day", 260) is None


def test_record_to_lyrics_plain_only():
    lyr = lrc.record_to_lyrics({"id": 5, "trackName": "t", "syncedLyrics": None, "plainLyrics": "a\nb"}, 100)
    assert lyr["synced"] is False and lyr["lines"] == [] and "estimated" in lyr["source"]
