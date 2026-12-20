"""
Lyrics from LRCLIB (https://lrclib.net), a free and open lyrics database.

Why not Whisper? Writing down SUNG words from audio is very hard (stretched vowels, instruments,
accents), and on a laptop CPU the models that can do it well take 20+ minutes per song. Chord apps
generally take the lyrics TEXT from a database and only work out WHEN each line is sung.

LRCLIB gives, for many songs, "synced" lyrics in LRC format: every line with its start time:
    [00:17.12] first line of the song
    [00:21.40] second line
That's exactly what the chord sheet needs. This module:
  * looks a song up (exact match by title + artist + length, then a fuzzy search)
  * parses LRC into timed lines and spreads each line's words across it
  * corrects a time offset between the LRC and YOUR file (YouTube versions often have a longer
    intro), by lining the lyric lines up with where singing is heard in the Demucs vocals stem
  * spreads plain (unsynced or pasted) lyrics over the parts of the song where someone sings

Network etiquette (from LRCLIB's docs): name the app in the User-Agent, send requests one at a time.
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from difflib import SequenceMatcher

import numpy as np

from .lyrics import retime_line

API = "https://lrclib.net/api"
USER_AGENT = "chordscope/1.0 (personal guitar practice app; https://github.com/)"
_TS = re.compile(r"\[(\d{1,3}):(\d{1,2}(?:\.\d{1,3})?)\]")
_WORD_TS = re.compile(r"<\d{1,3}:\d{1,2}(?:\.\d{1,3})?>")


# --------------------------------------------------------------------------------------
# LRC text -> timed lines
# --------------------------------------------------------------------------------------
def is_lrc(text: str) -> bool:
    return len(_TS.findall(text or "")) >= 3


def parse_lrc(text: str, duration: float | None = None) -> list[dict]:
    """
    LRC -> [{start, end, words: [{text, start, end, p}]}].
    A line ends when the next timestamp starts (a blank timestamped line marks a pause), capped
    so a line before a long instrumental break doesn't stretch over it.
    """
    stamped: list[tuple[float, str]] = []
    for raw in (text or "").splitlines():
        stamps = _TS.findall(raw)
        if not stamps:
            continue
        lyric = _WORD_TS.sub("", _TS.sub("", raw)).strip()
        for m, s in stamps:                       # "[00:10.00][01:20.00] chorus line" = repeats
            stamped.append((int(m) * 60 + float(s), lyric))
    stamped.sort(key=lambda x: x[0])

    lines = []
    for i, (start, lyric) in enumerate(stamped):
        if not lyric:
            continue
        nxt = stamped[i + 1][0] if i + 1 < len(stamped) else (duration or start + 6.0)
        n_words = len(lyric.split())
        # singing takes roughly 0.35-0.6 s per word; never run past the next line
        end = min(nxt - 0.05, start + max(1.5, 0.6 * n_words + 1.0))
        if end <= start:
            end = start + 0.5
        lines.append({"start": round(start, 3), "end": round(end, 3),
                      "words": retime_line(start, end, lyric)})
    return lines


def lines_to_lrc(lines: list[dict]) -> str:
    out = []
    for ln in lines:
        m, s = divmod(ln["start"], 60)
        out.append(f"[{int(m):02d}:{s:05.2f}] " + " ".join(w["text"] for w in ln["words"]))
    return "\n".join(out)


# --------------------------------------------------------------------------------------
# Talking to LRCLIB
# --------------------------------------------------------------------------------------
def _get(path: str, params: dict, timeout: float = 10.0):
    url = f"{API}/{path}?" + urllib.parse.urlencode({k: v for k, v in params.items() if v not in (None, "")})
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def _norm(s: str | None) -> str:
    s = (s or "").lower()
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", s)             # (feat. ...), [Remastered]
    s = re.sub(r"[^a-z0-9\u0900-\u097f ]+", " ", s)      # keep Latin, digits, Devanagari
    return " ".join(s.split())


def _score(rec: dict, title: str, artist: str | None, duration: float | None) -> float:
    """Higher is better. Title similarity matters most; length and artist break ties."""
    t = SequenceMatcher(None, _norm(rec.get("trackName")), _norm(title)).ratio()
    a = SequenceMatcher(None, _norm(rec.get("artistName")), _norm(artist)).ratio() if artist else 0.5
    d = 1.0
    if duration and rec.get("duration"):
        d = max(0.0, 1.0 - abs(rec["duration"] - duration) / 30.0)
    synced = 0.3 if rec.get("syncedLyrics") else 0.0
    return 2.0 * t + 0.6 * a + 1.0 * d + synced


def find_lyrics(title: str, artist: str | None = None, duration: float | None = None,
                album: str | None = None) -> dict | None:
    """
    Returns the best LRCLIB record, or None. Tries, one request at a time:
      1. exact: title + artist + length (LRCLIB allows +-2 s)
      2. search: title + artist
      3. search: title only (the "artist" from a file name is often wrong, e.g. a film's name)
    """
    if not title:
        return None
    if artist:
        rec = _get("get", {"track_name": title, "artist_name": artist, "album_name": album,
                           "duration": int(round(duration)) if duration else None})
        if rec and (rec.get("syncedLyrics") or rec.get("plainLyrics")) and not rec.get("instrumental"):
            return rec
        time.sleep(0.3)
    candidates: list[dict] = []
    for params in ([{"track_name": title, "artist_name": artist}] if artist else []) + [{"track_name": title}]:
        found = _get("search", params) or []
        candidates += [r for r in found if (r.get("syncedLyrics") or r.get("plainLyrics")) and not r.get("instrumental")]
        if candidates:
            break
        time.sleep(0.3)
    if not candidates:
        return None
    best = max(candidates, key=lambda r: _score(r, title, artist, duration))
    title_sim = SequenceMatcher(None, _norm(best.get("trackName")), _norm(title)).ratio()
    if title_sim < 0.6:                       # nothing that's really this song
        return None
    if duration and best.get("duration") and abs(best["duration"] - duration) > 45:
        return None                           # probably a different version (live, extended...)
    return best


# --------------------------------------------------------------------------------------
# Timing against YOUR recording
# --------------------------------------------------------------------------------------
def vocal_activity(y: np.ndarray, sr: int, fps: int = 10) -> np.ndarray:
    """0..1 loudness of the vocals stem, `fps` values per second."""
    hop = sr // fps
    n = len(y) // hop
    if n == 0:
        return np.zeros(0)
    rms = np.sqrt(np.mean(y[: n * hop].reshape(n, hop) ** 2, axis=1))
    ref = np.percentile(rms, 95) or 1.0
    return np.clip(rms / ref, 0.0, 1.0)


def _line_mask(lines: list[dict], n: int, fps: int, shift: float = 0.0) -> np.ndarray:
    mask = np.zeros(n)
    for ln in lines:
        a, b = int((ln["start"] + shift) * fps), int((ln["end"] + shift) * fps)
        if b > 0 and a < n:
            mask[max(a, 0):min(b, n)] = 1.0
    return mask


def estimate_offset(lines: list[dict], activity: np.ndarray, fps: int = 10,
                    max_shift: float = 30.0) -> tuple[float, float]:
    """
    How many seconds to ADD to the LRC times so lines sit where singing is heard.
    Tries every shift from -max_shift to +max_shift (0.1 s steps) and keeps the one where the
    "lyrics say someone sings" mask best matches the vocals' loudness (correlation).
    Returns (shift, gain): gain = how much better than no shift; tiny gains are ignored.
    """
    n = len(activity)
    if n == 0 or not lines:
        return 0.0, 0.0
    act = activity - activity.mean()

    def score(shift):
        m = _line_mask(lines, n, fps, shift)
        m = m - m.mean()
        denom = np.linalg.norm(m) * np.linalg.norm(act)
        return float(m @ act / denom) if denom else 0.0

    base = score(0.0)
    shifts = np.arange(-max_shift, max_shift + 1e-9, 1.0 / fps)
    scores = np.array([score(s) for s in shifts])
    best = int(scores.argmax())
    gain = float(scores[best] - base)
    if gain < 0.05:                     # not clearly better: trust the LRC as it is
        return 0.0, gain
    return round(float(shifts[best]), 2), gain


def shift_lines(lines: list[dict], shift: float) -> list[dict]:
    if not shift:
        return lines
    out = []
    for ln in lines:
        out.append({"start": round(ln["start"] + shift, 3), "end": round(ln["end"] + shift, 3),
                    "words": [{**w, "start": round(w["start"] + shift, 3), "end": round(w["end"] + shift, 3)}
                              for w in ln["words"]]})
    return [ln for ln in out if ln["end"] > 0]


def spread_plain(text: str, activity: np.ndarray | None, duration: float, fps: int = 10) -> list[dict]:
    """
    Plain lyrics (no timestamps): give each line a slice of the time where someone is singing,
    in order, in proportion to its length. A first guess; Edit lyrics fixes the rest.
    """
    rows = [r.strip() for r in (text or "").splitlines()]
    rows = [r for r in rows if r and not re.fullmatch(r"\[.*\]|\(.*\)", r)]   # drop [Chorus] etc.
    if not rows:
        return []
    if activity is not None and len(activity) and activity.max() > 0:
        sung = np.flatnonzero(activity > 0.25) / fps
    else:
        sung = np.array([])
    if len(sung) < 10:                                   # no vocal info: use 8% .. 92% of the song
        sung = np.linspace(duration * 0.08, duration * 0.92, 1000)
    weights = np.array([len(r) + 4 for r in rows], dtype=float)
    cum = np.concatenate([[0], np.cumsum(weights) / weights.sum()])
    idx = np.minimum((cum * (len(sung) - 1)).astype(int), len(sung) - 1)
    lines = []
    for i, r in enumerate(rows):
        start = float(sung[idx[i]])
        end = float(sung[max(idx[i + 1] - 1, idx[i])])
        # never stretch a line over an instrumental gap: cap at a realistic singing length
        end = min(end, start + 0.6 * len(r.split()) + 1.5)
        end = max(end, start + 0.8)
        lines.append({"start": round(start, 3), "end": round(end, 3), "words": retime_line(start, end, r)})
    return lines


def record_to_lyrics(rec: dict, duration: float | None) -> dict:
    synced = rec.get("syncedLyrics")
    lines = parse_lrc(synced, duration) if synced else []
    return {
        "source": "LRCLIB" + ("" if synced else " (no timings: estimated)"),
        "provider": "lrclib", "lrclib_id": rec.get("id"),
        "matched": {"title": rec.get("trackName"), "artist": rec.get("artistName"),
                    "album": rec.get("albumName"), "duration": rec.get("duration")},
        "synced": bool(synced), "plain": rec.get("plainLyrics"),
        "language": None, "lines": lines, "offset": 0.0, "edited": False,
    }
