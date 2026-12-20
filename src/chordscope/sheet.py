"""
Chord sheet = lyrics with each chord written above the word where it changes (Day 6).

Inputs: the chord timeline (from hmm.py) and the timed lyrics (from lyrics.py).
Output: a list of blocks the frontend draws top to bottom:

    {"type": "inst", "label": "Intro" | None, "start", "end", "chords": [{label, start, end}, ...]}
    (long chord-only stretches are split into rows of 4 bars; continuation rows have label None)
    {"type": "line", "start", "end", "carry": "G:maj",
     "words": [{"text", "start", "end", "p", "chords": [{label, start}]}, ...]}

Rules (the same ones a person writing a chord sheet follows):
  * A chord change goes above the word being sung at that moment, or the next word if it
    happens in a short breath between words.
  * A change shortly before a line starts (up to `lead` seconds) belongs to the line's first word.
  * Changes in the gaps between sung lines (intro, solos, outro) become instrumental rows.
  * "carry" is the chord still ringing when a line starts without a new change, so you always
    know what to play at the start of every line.
  * Very short chords (under half a beat) are left out: nobody can play them and they are
    usually recognition noise.
"""

from __future__ import annotations

from bisect import bisect_right

NO_CHORD = "N"


CHANGE_EARLY = 0.15


def clean_chords(chords: list[dict], tempo: float | None, min_beats: float = 0.5) -> list[dict]:
    """Drop "N" and too-short chords, then merge neighbours that ended up with the same label."""
    min_dur = max(0.25, min_beats * 60.0 / tempo) if tempo else 0.3
    kept = [c for c in chords if c["label"] != NO_CHORD and c["end"] - c["start"] >= min_dur]
    out: list[dict] = []
    for c in kept:
        if out and out[-1]["label"] == c["label"]:
            out[-1]["end"] = c["end"]
        else:
            out.append({"label": c["label"], "start": c["start"], "end": c["end"]})
    return out


def _active_at(chords: list[dict], starts: list[float], t: float) -> str | None:
    i = bisect_right(starts, t) - 1
    if i >= 0 and chords[i]["end"] > t - 0.05:
        return chords[i]["label"]
    return None


def _rows(label: str | None, chords: list[dict], tempo: float | None, start: float, end: float,
          bars: int = 4) -> list[dict]:
    """Split a chord-only stretch into rows of `bars` bars (4/4 assumed), like a chord chart."""
    row_len = bars * 4 * 60.0 / tempo if tempo else 10.0
    rows: list[dict] = []
    for c in chords:
        if not rows or c["start"] - rows[-1]["chords"][0]["start"] >= row_len * 0.98 or len(rows[-1]["chords"]) >= 8:
            rows.append({"type": "inst", "label": label if not rows else None,
                         "start": start if not rows else c["start"], "end": end, "chords": []})
        rows[-1]["chords"].append(c)
    for a, b in zip(rows, rows[1:]):
        a["end"] = b["start"]
    return rows


def build_sheet(chords: list[dict], lines: list[dict] | None, tempo: float | None = None,
                duration: float | None = None, lead: float = 1.0) -> list[dict]:
    chords = clean_chords(chords, tempo)
    starts = [c["start"] for c in chords]
    lines = [ln for ln in (lines or []) if ln.get("words")]
    end_time = duration or (chords[-1]["end"] if chords else 0.0)

    if not lines:
        return _rows(None, chords, tempo, 0.0, end_time)

    # Each line "owns" chord changes from (its start - lead) to the start of the next line's window.
    windows = []
    for i, ln in enumerate(lines):
        prev_end = lines[i - 1]["end"] if i else -1e9
        w_start = max(ln["start"] - lead, (prev_end + ln["start"]) / 2 if i else ln["start"] - lead)
        windows.append((w_start, ln["end"]))

    blocks: list[dict] = []
    pending_inst: list[dict] = []
    ci = 0

    def flush_inst(label: str, start: float, end: float) -> None:
        if pending_inst:
            blocks.extend(_rows(label, list(pending_inst), tempo, start, end))
            pending_inst.clear()

    gap_start = 0.0
    for li, (ln, (w_start, w_end)) in enumerate(zip(lines, windows)):
        # chords that start before this line's window -> instrumental (intro / between lines)
        while ci < len(chords) and chords[ci]["start"] < w_start:
            pending_inst.append(chords[ci]); ci += 1
        flush_inst("Intro" if li == 0 else "Instrumental", gap_start, w_start)

        words = [dict(w, chords=[]) for w in ln["words"]]
        word_ends = [w["end"] for w in words]
        while ci < len(chords) and chords[ci]["start"] <= w_end:
            t = chords[ci]["start"]
            # the word being sung at t, or the next word if t falls in a gap. A change in the last
            # moment of a word (within CHANGE_EARLY s of its end) belongs to the next word: the
            # chord is struck a hair before the syllable it goes with.
            wi = min(bisect_right(word_ends, t + CHANGE_EARLY), len(words) - 1)
            words[wi]["chords"].append({"label": chords[ci]["label"], "start": t})
            ci += 1

        carry = None
        if not words[0]["chords"]:
            carry = _active_at(chords, starts, ln["start"])
        blocks.append({"type": "line", "start": ln["start"], "end": ln["end"], "carry": carry, "words": words})
        gap_start = w_end

    while ci < len(chords):
        pending_inst.append(chords[ci]); ci += 1
    flush_inst("Outro", gap_start, end_time)
    return blocks


def sheet_text(blocks: list[dict], name=lambda label: label) -> str:
    """Plain-text chord sheet (chords on the line above the words). Used by tests and the CLI."""
    out = []
    for b in blocks:
        if b["type"] == "inst":
            out.append(f"[{b['label'] or ''}]  " + "  ".join(name(c["label"]) for c in b["chords"]))
            continue
        chord_row, word_row = "", ""
        if b["carry"]:
            chord_row = f"({name(b['carry'])})"
            word_row = " " * len(chord_row)
            chord_row += " "; word_row += " "
        for w in b["words"]:
            col = len(word_row)
            labels = " ".join(name(c["label"]) for c in w["chords"])
            if labels:
                chord_row = chord_row.ljust(col) + labels + " "
            word_row += w["text"] + " "
        out.append(chord_row.rstrip())
        out.append(word_row.rstrip())
    return "\n".join(out)
