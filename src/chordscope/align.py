"""
Word timing: find when each lyric word is actually sung.

LRCLIB gives a time for the start of every line, but not for the words inside it. Until now we
spread a line's words evenly by length, which puts a chord a word early or late whenever the
singer holds a note or pauses mid-line.

Here we *force-align* the known lyrics to the separated vocals with Whisper: instead of asking the
model what was sung (slow, and it mishears), we give it the words and ask only where in the audio
each one is. That needs one encoder pass per ~30 s of audio and no decoding, so a whole song takes
well under a minute on a laptop CPU.

Every line keeps its LRCLIB start as an anchor. If the alignment for a line looks wrong (its first
word lands far from the line's start, or the words are squashed together), that line keeps its
even spread instead, so this step can only improve the sheet.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

SR = 16000
WINDOW = 29.0            # seconds of audio per alignment pass (Whisper sees 30 s at most)
PAD_BEFORE = 0.5         # start each window a little before the first line's LRC time
MAX_DRIFT = 1.5          # an aligned line may start at most this far from its LRC time
MIN_WORD = 0.06          # a word shorter than this is treated as squashed
EARLY = 0.35             # a line's first word may start this much before its LRC time

_model = None


def available() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except Exception:
        return False


def _load_model(size: str = "small"):
    global _model
    if _model is None:
        import os
        from faster_whisper import WhisperModel
        _model = WhisperModel(size, device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 4)
    return _model


def _language(lines: list[dict]) -> str:
    text = " ".join(w["text"] for ln in lines for w in ln["words"])
    if re.search(r"[\u0900-\u097F]", text):
        return "hi"
    return "en"


def _windows(lines: list[dict], duration: float) -> list[tuple[float, float, list[int]]]:
    """Group consecutive lines into windows of at most WINDOW seconds: (start, end, line indices)."""
    out, i, n = [], 0, len(lines)
    while i < n:
        ws = max(0.0, lines[i]["start"] - PAD_BEFORE)
        group = [i]
        j = i + 1
        # a line's words end before the next line starts, so the group fits if the next start does
        while j < n and lines[j]["start"] - ws <= WINDOW - 2.0 and (j + 1 >= n or lines[j + 1]["start"] - ws <= WINDOW):
            group.append(j)
            j += 1
        next_start = lines[j]["start"] if j < n else duration
        we = min(ws + WINDOW, max(next_start - 0.05, lines[group[-1]]["end"] + 0.5), duration)
        out.append((ws, we, group))
        i = j
    return out


def _align_window(model, tokenizer, audio: np.ndarray, ws: float, we: float, words: list[str]) -> list[tuple[float, float, float]]:
    """(start, end, probability) for each word, in song time."""
    from faster_whisper.audio import pad_or_trim

    chunk = audio[int(ws * SR): int(we * SR)]
    if len(chunk) < SR // 4 or not words:
        return []
    features = model.feature_extractor(chunk)
    num_frames = features.shape[-1]
    features = pad_or_trim(features, 3000)
    enc = model.encode(features)

    # character offset of every word in the text we hand to the tokenizer
    text, starts = "", []
    for w in words:
        text += " "
        starts.append(len(text))
        text += w
    tokens = tokenizer.encode(text)
    aligned = model.find_alignment(tokenizer, [tokens], enc, num_frames)[0]

    # map the tokenizer's words back to ours by character position
    res: list[list[tuple[float, float, float]]] = [[] for _ in words]
    pos, m = 0, 0
    for a in aligned:
        lo, hi = pos, pos + len(a["word"])
        pos = hi
        while m < len(words) and starts[m] < lo:
            m += 1
        k = m
        while k < len(words) and starts[k] < hi:          # usually exactly one of our words
            res[k].append((ws + float(a["start"]), ws + float(a["end"]), float(a["probability"])))
            k += 1
    out = []
    for r in res:
        if not r:
            out.append(None)
        else:
            out.append((min(x[0] for x in r), max(x[1] for x in r), float(np.mean([x[2] for x in r]))))
    return out


def align_lines(vocals: str | Path | np.ndarray, lines: list[dict], duration: float | None = None,
                model_size: str = "small", progress=None) -> tuple[list[dict], dict]:
    """
    Return (lines with real word times, stats). Lines keep their text; only times change.
    `vocals` is a path to the vocals stem (or a 16 kHz mono array).
    """
    from faster_whisper.audio import decode_audio
    from faster_whisper.tokenizer import Tokenizer

    if not lines:
        return lines, {"aligned": 0, "lines": 0}
    audio = vocals if isinstance(vocals, np.ndarray) else decode_audio(str(vocals), sampling_rate=SR)
    duration = duration or len(audio) / SR
    model = _load_model(model_size)
    lang = _language(lines)
    tokenizer = Tokenizer(model.hf_tokenizer, model.model.is_multilingual, task="transcribe", language=lang)

    new_lines = [dict(ln, words=[dict(w) for w in ln["words"]]) for ln in lines]
    windows = _windows(lines, duration)
    ok_lines, rejected = 0, {}
    for wi, (ws, we, group) in enumerate(windows):
        words = [w["text"] for li in group for w in lines[li]["words"]]
        try:
            times = _align_window(model, tokenizer, audio, ws, we, words)
        except Exception:
            times = []
        times = _fix_stretched(times)
        k = 0
        for li in group:
            n = len(lines[li]["words"])
            t = times[k:k + n] if len(times) >= k + n else []
            k += n
            t = _anchor_first(lines[li], t)
            why = _reject_reason(lines[li], t)
            if why is None:
                _apply(new_lines[li], t)
                ok_lines += 1
            else:
                rejected[why] = rejected.get(why, 0) + 1
        if progress:
            progress((wi + 1) / len(windows))
    _make_monotonic(new_lines)
    return new_lines, {"aligned": ok_lines, "lines": len(lines), "language": lang, "kept_estimate": rejected}


def _fix_stretched(times: list) -> list:
    """
    Whisper's attention alignment stretches a word that follows a pause back over the silence
    before it. Like faster-whisper's own clean-up, cap each word at a few times the median word
    length by moving its start later.
    """
    good = [x for x in times if x is not None]
    if len(good) < 3:
        return times
    med = float(np.median([e - s for s, e, _ in good]))
    cap = max(0.8, 3.0 * med)
    return [None if x is None else (max(x[0], x[1] - cap), x[1], x[2]) for x in times]


def _anchor_first(line: dict, t: list) -> list:
    """A line's first word can't start long before the line's own LRC time."""
    if not t or t[0] is None:
        return t
    s, e, p = t[0]
    if s < line["start"] - EARLY:
        s = min(line["start"] - 0.1, e - MIN_WORD)
    return [(s, e, p)] + list(t[1:])


def _reject_reason(line: dict, t: list) -> str | None:
    if not t or any(x is None for x in t):
        return "no result"
    if abs(t[0][0] - line["start"]) > MAX_DRIFT:
        return "far from line time"
    starts = [x[0] for x in t]
    if any(b < a - 0.01 for a, b in zip(starts, starts[1:])):
        return "out of order"
    squashed = sum(1 for x in t if x[1] - x[0] < MIN_WORD)
    if len(t) > 2 and squashed > len(t) / 2:
        return "squashed"
    return None


def _apply(line: dict, t: list) -> None:
    for w, (s, e, p) in zip(line["words"], t):
        w["start"], w["end"] = round(s, 3), round(max(e, s + MIN_WORD), 3)
        w["aligned"] = True
    line["start"] = line["words"][0]["start"]
    line["end"] = line["words"][-1]["end"]


def _make_monotonic(lines: list[dict]) -> None:
    """Lines and words never overlap their neighbours after mixing aligned and estimated lines."""
    prev_end = 0.0
    for ln in lines:
        for w in ln["words"]:
            if w["start"] < prev_end:
                w["start"] = round(prev_end, 3)
            if w["end"] <= w["start"]:
                w["end"] = round(w["start"] + MIN_WORD, 3)
            prev_end = w["start"]
        ln["start"] = ln["words"][0]["start"] if ln["words"] else ln["start"]
        ln["end"] = max(ln["end"], ln["words"][-1]["end"]) if ln["words"] else ln["end"]
