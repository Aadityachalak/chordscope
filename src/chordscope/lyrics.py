"""
Lyrics from the audio itself (Day 6).

Whisper (OpenAI's speech-recognition model, run through the fast `faster-whisper` library) listens
to the song and writes down the words, with a start and end time for EVERY word. Those times are
what let us put each chord above the exact word where it changes (see sheet.py).

Works best on the Demucs **vocals** stem (no guitars or drums to confuse it). Without Demucs it
falls back to the full mix, which works but makes more mistakes.

Whisper on music has two known failure modes, and we guard against both:
  * Hallucination: during instrumental parts it may "hear" phrases like "Thank you for watching"
    (it was trained on lots of YouTube subtitles). We use voice-activity detection to skip
    non-vocal parts, and drop segments it isn't confident about or that match known junk phrases.
  * Repetition loops: once wrong, it can repeat a line forever. condition_on_previous_text=False
    stops each segment from copying the last one.

Install:  pip install faster-whisper     (first run downloads the model: "small" is ~460 MB)
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "data" / "cache"
LYRICS_VERSION = 1
DEFAULT_MODEL = "small"     # tiny / base / small / medium. small = good balance on a laptop CPU.

# Phrases Whisper invents during music, from its YouTube-subtitle training data.
_JUNK = re.compile(
    r"(thank(s| you) for watching|subscribe|like and subscribe|subtitles? by|captions? by|"
    r"amara\.org|transcribed by|www\.|\.com\b|^\W*(music|applause|laughter|instrumental)\W*$|^[\W♪♫]*$)",
    re.IGNORECASE)

_model_cache: dict[str, object] = {}


def whisper_available() -> bool:
    import importlib.util
    return importlib.util.find_spec("faster_whisper") is not None


def _get_model(size: str):
    if size not in _model_cache:
        import os

        from faster_whisper import WhisperModel
        # int8 on CPU: ~4x faster than float32, nearly the same accuracy. Use every core.
        _model_cache[size] = WhisperModel(size, device="cpu", compute_type="int8",
                                          cpu_threads=os.cpu_count() or 4)
    return _model_cache[size]


def _hash(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------------------
# Turning Whisper output into lines of timed words
# --------------------------------------------------------------------------------------
def words_to_lines(words: list[dict], max_gap: float = 0.8, max_words: int = 12,
                   max_len: float = 7.0) -> list[dict]:
    """
    Split a flat list of {text, start, end} words into display lines.
    A new line starts after a pause longer than max_gap seconds, after punctuation that ends a
    phrase (once the line has a few words), or when the line gets too long.
    """
    lines: list[dict] = []
    cur: list[dict] = []
    for w in words:
        if cur:
            gap = w["start"] - cur[-1]["end"]
            too_long = len(cur) >= max_words or (w["end"] - cur[0]["start"]) > max_len
            phrase_end = cur[-1]["text"].rstrip()[-1:] in ".?!;" and len(cur) >= 3
            if gap > max_gap or too_long or phrase_end or w.get("segment_start"):
                lines.append(cur)
                cur = []
        cur.append(w)
    if cur:
        lines.append(cur)
    return [{"start": ln[0]["start"], "end": ln[-1]["end"],
             "words": [{k: v for k, v in w.items() if k != "segment_start"} for w in ln]} for ln in lines]


def _clean_segments(segments) -> list[dict]:
    """Whisper segments -> flat word list, with hallucination filters applied."""
    words: list[dict] = []
    for seg in segments:
        text = (seg.text or "").strip()
        if not text or _JUNK.search(text):
            continue
        if seg.no_speech_prob > 0.6 and seg.avg_logprob < -0.8:     # probably not singing
            continue
        if seg.compression_ratio > 2.4:                             # "la la la la la ..." loops
            continue
        first = True
        for w in seg.words or []:
            t = w.word.strip()
            if not t:
                continue
            words.append({"text": t, "start": round(float(w.start), 3), "end": round(float(w.end), 3),
                          "p": round(float(w.probability), 2), "segment_start": first})
            first = False
    return words


def _drop_loops(lines: list[dict]) -> list[dict]:
    """Drop the same line repeated 3+ times back to back (a Whisper repetition loop)."""
    out, run = [], 0
    for ln in lines:
        text = " ".join(w["text"].lower() for w in ln["words"])
        if out and text == " ".join(w["text"].lower() for w in out[-1]["words"]):
            run += 1
            if run >= 2:      # allow a line twice (choruses repeat!), not 3+ times back to back
                continue
        else:
            run = 0
        out.append(ln)
    return out


# --------------------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------------------
def transcribe(audio_path: str | Path, model_size: str = DEFAULT_MODEL, language: str | None = None,
               source_label: str = "full mix", use_cache: bool = True) -> dict:
    """
    audio_path:   the vocals stem if available, otherwise the song itself.
    language:     None = auto-detect, or a code like "en" / "hi".
    Returns {"source", "language", "language_probability", "lines": [{start, end, words:[...]}]}.
    """
    audio_path = Path(audio_path)
    key = f"lyrics_{_hash(audio_path)}_{model_size}_{language or 'auto'}_v{LYRICS_VERSION}"
    cache = CACHE_DIR / f"{key}.json"
    if use_cache and cache.exists():
        return json.loads(cache.read_text())

    import librosa
    audio, _ = librosa.load(audio_path, sr=16000, mono=True)   # Whisper expects 16 kHz mono
    audio = audio.astype(np.float32)

    model = _get_model(model_size)
    # beam_size=1 (greedy decoding) is 2-4x faster than the default 5 on a laptop CPU, and on a
    # clean vocals stem the words come out nearly the same.
    segments, info = model.transcribe(
        audio, language=language, word_timestamps=True, beam_size=1,
        vad_filter=True, vad_parameters={"min_silence_duration_ms": 500},
        condition_on_previous_text=False,
        hallucination_silence_threshold=2.0,
    )
    words = _clean_segments(list(segments))
    lines = _drop_loops(words_to_lines(words))
    result = {
        "source": f"whisper-{model_size} on {source_label}",
        "language": info.language,
        "language_probability": round(float(info.language_probability), 2),
        "lines": lines,
        "edited": False,
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(result))
    return result


def retime_line(start: float, end: float, text: str) -> list[dict]:
    """
    For user-edited lines: we know when the line starts and ends but not each new word, so spread
    the words across the line in proportion to their length (longer words take longer to sing).
    """
    tokens = text.split()
    if not tokens:
        return []
    weights = np.array([len(t) + 2 for t in tokens], dtype=float)
    edges = start + (end - start) * np.concatenate([[0], np.cumsum(weights) / weights.sum()])
    return [{"text": t, "start": round(float(edges[i]), 3), "end": round(float(edges[i + 1]), 3), "p": 1.0}
            for i, t in enumerate(tokens)]
