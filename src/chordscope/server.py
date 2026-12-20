"""
The web backend (FastAPI). Day 5, extended on Day 6 with lyrics and the web app.

What it does
------------
1. You upload a song           POST /api/songs                 -> {"id": ..., "status": "queued"}
2. It's analysed in the background by one worker thread
3. The page polls              GET  /api/songs/{id}            -> status, stage, flags
4. It fetches the chord sheet  GET  /api/songs/{id}/result     -> chords + lyrics + sheet
5. The player streams audio    GET  /api/songs/{id}/audio      (supports seeking / HTTP Range)

Why background jobs: analysis takes from ~1 minute to ~20 (with Demucs on a laptop CPU), far
longer than an HTTP request should stay open. The upload returns an id immediately.

Stages, each one saved as soon as it finishes so the page improves while you watch:
  1. "chords"      chords from the full mix                (~10-60 s)   -> status "done"
  2. "lyrics"      look the lyrics up on LRCLIB            (a few seconds)
  3. "separating"  Demucs splits vocals / other / ...      (~15 min the first time)
  4. "refining"    chords again from the "other" stem, and the lyric timing is lined up with
                   where singing is heard in the "vocals" stem
Lyrics come from LRCLIB (a free lyrics database) rather than speech recognition, which mishears
sung words. If a song isn't found, the page offers: search again with another title/artist, paste
lyrics, or (slow, less accurate) transcribe them with Whisper.
"refining": true while stages 2-4 are still running. Anything that fails after stage 1 leaves the
earlier result in place and records a warning, so the user always has something to play along to.

Storage: data/library/<id>/  (id = hash of the file, so the same song uploaded twice is reused)
    audio.<ext>        the upload
    meta.json          title, status, stage, warnings
    result.json        chords (analyze() output)
    lyrics.json        Whisper lyrics
    lyrics_edit.json   the user's corrections (always wins over lyrics.json)
    stems/             Demucs output for this song

Run it:   python scripts/serve.py      then open http://127.0.0.1:8000
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import align as align_mod
from . import lrc
from . import lyrics as lyrics_mod
from . import pipeline
from .sheet import build_sheet, clean_chords

REPO_ROOT = Path(__file__).resolve().parents[2]
LIBRARY = REPO_ROOT / "data" / "library"
WEB_DIR = Path(__file__).resolve().parent / "web"
ALLOWED_EXT = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}
MAX_UPLOAD_MB = 60
STEM_CHOICES = {
    "default": "default",
    "none": None,
    "other": ("other",),
    "other+bass": ("other", "bass"),
    "no_vocals": ("drums", "bass", "other"),
}
LYRICS_MODEL = lyrics_mod.DEFAULT_MODEL

# One worker: analysis is CPU-heavy, running two at once would just make both slower.
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="analyze")
# Guards meta/result reads and writes. On Windows, replacing a file another thread has open fails,
# so readers and the writer take turns.
_lock = threading.RLock()


# --------------------------------------------------------------------------------------
# Library helpers
# --------------------------------------------------------------------------------------
def _dir(song_id: str) -> Path:
    if not song_id.isalnum():           # ids are hex hashes; refuse anything path-like
        raise HTTPException(404, "song not found")
    return LIBRARY / song_id


def _read_json(path: Path):
    with _lock:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _write_json(path: Path, data) -> None:
    with _lock:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)               # atomic: readers never see a half-written file


def _read_meta(song_id: str) -> dict:
    meta = _read_json(_dir(song_id) / "meta.json")
    if meta is None:
        raise HTTPException(404, "song not found")
    return meta


def _write_meta(song_id: str, **updates) -> dict:
    with _lock:
        meta = _read_json(_dir(song_id) / "meta.json") or {}
        meta.update(updates)
        _write_json(_dir(song_id) / "meta.json", meta)
        return meta


def _add_warning(song_id: str, text: str) -> None:
    with _lock:
        warnings = _read_meta(song_id).get("warnings") or []
        if text not in warnings:
            _write_meta(song_id, warnings=warnings + [text])


def _audio_file(song_id: str) -> Path:
    files = list(_dir(song_id).glob("audio.*"))
    if not files:
        raise HTTPException(404, "audio missing")
    return files[0]


_PUBLIC = ("id", "title", "artist", "filename", "status", "stage", "error", "warnings", "refining",
           "result_stems", "lyrics_status", "lyrics_source", "lyrics_edited", "lyrics_offset", "lyrics_match", "language",
           "uploaded_at", "finished_at", "stems", "key", "duration", "tempo", "capo")


def _public(meta: dict) -> dict:
    return {k: meta.get(k) for k in _PUBLIC if k in meta}


_JUNK_BRACKET = re.compile(r"[\(\[][^\)\]]*(official|lyric|video|audio|visuali[sz]er|hd|4k|remaster|"
                           r"version|full song|mv)[^\)\]]*[\)\]]", re.IGNORECASE)


def clean_title(filename: str) -> tuple[str, str | None]:
    """
    'Green Day - Boulevard of Broken Dreams (Official Audio).mp3' -> ('Boulevard of Broken Dreams', 'Green Day')
    Everything from the first "(Official ...)"/"[Lyrics Video]"-style bracket on is dropped
    (YouTube titles often list actors after it).
    """
    name = Path(filename).stem.replace("_", " ")
    m = _JUNK_BRACKET.search(name)
    if m:
        name = name[: m.start()]
    name = re.sub(r"\s+", " ", name).strip(" -–|")
    if " - " in name:
        artist, title = name.split(" - ", 1)
        return title.strip() or name, artist.strip() or None
    return name or Path(filename).stem, None


# --------------------------------------------------------------------------------------
# The background job
# --------------------------------------------------------------------------------------
def _resolve_stems(choice: str):
    stems = STEM_CHOICES.get(choice, "default")
    return pipeline.DEFAULT_STEMS if stems == "default" else stems


def _save_chords(song_id: str, meta: dict, result: dict) -> None:
    result["source"] = meta.get("filename", result["source"])
    _write_json(_dir(song_id) / "result.json", result)
    best = result["capo"][0] if result["capo"] else None
    _write_meta(song_id, key=result["key"]["name"] if result["key"] else None,
                duration=result["duration"], tempo=result["tempo"],
                capo=best["capo"] if best else 0, result_stems=result["settings"]["stems"])


def _vocals_path(song_id: str) -> Path | None:
    from .separate import stem_paths
    files = list(_dir(song_id).glob("audio.*"))
    if not files:
        return None
    p = stem_paths(files[0], _dir(song_id) / "stems")["vocals"]
    return p if p.exists() else None


def _vocal_activity(song_id: str):
    """Loudness of the vocals stem, 10 values per second, or None without Demucs."""
    p = _vocals_path(song_id)
    if p is None:
        return None
    import librosa
    y, sr = librosa.load(p, sr=8000, mono=True)
    return lrc.vocal_activity(y, sr)


def _duration(song_id: str) -> float:
    res = _read_json(_dir(song_id) / "result.json") or {}
    return float(res.get("duration") or 0)


def _save_lyrics(song_id: str, lyr: dict, status: str = "done", clear_edits: bool = False) -> None:
    _write_json(_dir(song_id) / "lyrics.json", lyr)
    if clear_edits:
        (_dir(song_id) / "lyrics_edit.json").unlink(missing_ok=True)
    _write_meta(song_id, lyrics_status=status if lyr.get("lines") else "not_found",
                lyrics_source=lyr.get("source"), lyrics_edited=False if clear_edits else _read_meta(song_id).get("lyrics_edited", False),
                lyrics_offset=lyr.get("offset", 0.0), lyrics_match=lyr.get("matched"))


def _align(song_id: str, lyr: dict) -> dict:
    """
    Fit lyric timing to THIS recording using the vocals stem (when Demucs has run):
      synced lyrics -> find the time offset that best matches where singing is heard
      plain lyrics  -> spread the lines over the parts where someone sings
    """
    activity = _vocal_activity(song_id)
    duration = _duration(song_id)
    if lyr.get("synced") and lyr.get("raw_lines"):
        shift = 0.0
        if activity is not None:
            shift, _gain = lrc.estimate_offset(lyr["raw_lines"], activity)
        lyr["lines"] = lrc.shift_lines(lyr["raw_lines"], shift)
        lyr["offset"] = shift
    elif lyr.get("plain"):
        lyr["lines"] = lrc.spread_plain(lyr["plain"], activity, duration)
        lyr["timing"] = "from vocals" if activity is not None else "rough guess"
    return lyr


def _word_align(song_id: str, lyr: dict) -> dict:
    """Find when each word is actually sung (needs the vocals stem and faster-whisper). Never raises."""
    vocals = _vocals_path(song_id)
    if vocals is None or not lyr.get("lines") or not align_mod.available():
        return lyr
    try:
        lines, stats = align_mod.align_lines(vocals, lyr["lines"], _duration(song_id) or None, model_size=LYRICS_MODEL)
        lyr["lines"], lyr["word_timing"], lyr["word_timing_stats"] = lines, "aligned", stats
        print(f"  word timing for {song_id}: {stats['aligned']} of {stats['lines']} lines aligned")
    except Exception:  # noqa: BLE001 - keep the estimated timing
        traceback.print_exc()
    return lyr


def _needs_word_timing(song_id: str) -> bool:
    lyr = _read_json(_dir(song_id) / "lyrics.json")
    return bool(lyr and lyr.get("lines") and lyr.get("provider") in ("lrclib", "pasted")
                and lyr.get("word_timing") != "aligned" and not _read_meta(song_id).get("lyrics_edited")
                and _vocals_path(song_id) is not None and align_mod.available())


def _word_align_job(song_id: str) -> None:
    """Background job: word timing for lyrics that only have line times."""
    if not _needs_word_timing(song_id):
        return
    _write_meta(song_id, stage="refining", refining=True)
    try:
        lyr = _read_json(_dir(song_id) / "lyrics.json")
        texts = [w["text"] for ln in lyr["lines"] for w in ln["words"]]
        lyr = _word_align(song_id, lyr)
        now = _read_json(_dir(song_id) / "lyrics.json") or {}
        # only save if nobody replaced the lyrics while we worked
        if [w["text"] for ln in now.get("lines", []) for w in ln["words"]] == texts and not _read_meta(song_id).get("lyrics_edited"):
            _save_lyrics(song_id, lyr)
    finally:
        _write_meta(song_id, stage="done", refining=False)


def _queue_word_timing(song_id: str) -> None:
    if _needs_word_timing(song_id):
        _executor.submit(_word_align_job, song_id)


def _lookup_lyrics(song_id: str, title: str | None = None, artist: str | None = None) -> bool:
    """Find lyrics on LRCLIB and save them. Returns True if found. Never raises."""
    meta = _read_meta(song_id)
    title = title or meta.get("title")
    artist = artist if artist is not None else meta.get("artist")
    _write_meta(song_id, lyrics_status="running")
    try:
        rec = lrc.find_lyrics(title, artist, _duration(song_id) or None)
    except Exception as e:  # noqa: BLE001 - offline, LRCLIB down...
        traceback.print_exc()
        _write_meta(song_id, lyrics_status="error")
        _add_warning(song_id, f"Couldn't reach the lyrics database ({type(e).__name__}). "
                              "Check the internet connection, then use Find lyrics.")
        return False
    if not rec:
        _write_meta(song_id, lyrics_status="not_found", lyrics_source=None)
        return False
    lyr = lrc.record_to_lyrics(rec, _duration(song_id))
    lyr["raw_lines"] = lyr["lines"]
    _save_lyrics(song_id, _align(song_id, lyr), clear_edits=True)
    _queue_word_timing(song_id)
    return True


def _realign_lyrics(song_id: str) -> None:
    """After Demucs: redo the timing against the vocals (not if the user corrected it by hand)."""
    lyr = _read_json(_dir(song_id) / "lyrics.json")
    if not lyr or lyr.get("provider") not in ("lrclib", "pasted") or _read_meta(song_id).get("lyrics_edited"):
        return
    _save_lyrics(song_id, _word_align(song_id, _align(song_id, lyr)))


def _transcribe_job(song_id: str) -> None:
    """On demand only: Whisper speech recognition (slow on a laptop, often mishears singing)."""
    if not lyrics_mod.whisper_available():
        _write_meta(song_id, lyrics_status="not_found")
        _add_warning(song_id, "Transcribing needs Whisper: pip install faster-whisper")
        return
    _write_meta(song_id, lyrics_status="transcribing", stage="lyrics", refining=True)
    try:
        vocals = _vocals_path(song_id)
        src = vocals or _audio_file(song_id)
        lyr = lyrics_mod.transcribe(src, model_size=LYRICS_MODEL, source_label="vocals stem" if vocals else "full mix")
        lyr["provider"] = "whisper"
        _save_lyrics(song_id, lyr, status="done" if lyr["lines"] else "none", clear_edits=True)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        _write_meta(song_id, lyrics_status="error")
        _add_warning(song_id, f"Couldn't transcribe the lyrics ({type(e).__name__}: {str(e)[:160]})")
    finally:
        _write_meta(song_id, stage="done", refining=False)


def _reuse_old_stems(meta: dict, audio: Path, stems_dir: Path) -> None:
    """
    Songs separated before the web app existed (scripts/separate.py) have stems in
    data/stems/htdemucs/<original file name>/. Copy them instead of running Demucs again.
    """
    from .separate import STEMS, STEMS_DIR, stem_paths
    target = stem_paths(audio, stems_dir)
    if all(p.exists() for p in target.values()):
        return
    old = stem_paths(Path(meta.get("filename") or ""), STEMS_DIR)
    if meta.get("filename") and all(p.exists() for p in old.values()):
        target["other"].parent.mkdir(parents=True, exist_ok=True)
        for s in STEMS:
            shutil.copyfile(old[s], target[s])


def _run_job(song_id: str) -> None:
    meta = _read_meta(song_id)
    stems = _resolve_stems(meta.get("stems", "default"))
    want_lyrics = meta.get("lyrics", True)
    audio = _audio_file(song_id)
    stage = lambda name: _write_meta(song_id, stage=name)  # noqa: E731
    _write_meta(song_id, status="running", started_at=time.time(), warnings=[], refining=False, error=None)

    # 1. chords from the full mix: fast, so there's something to play along to within a minute
    stage("chords")
    try:
        _save_chords(song_id, meta, pipeline.analyze(audio, stems=None))
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        _write_meta(song_id, status="error", stage="error", error=f"{type(e).__name__}: {e}",
                    finished_at=time.time())
        return
    _write_meta(song_id, status="done", refining=True, finished_at=time.time())

    # 2. lyrics from LRCLIB: a few seconds, so they show up right after the chords
    if want_lyrics:
        stage("lyrics")
        _lookup_lyrics(song_id)
    else:
        _write_meta(song_id, lyrics_status="off")

    # 3 + 4. Demucs, then better chords from the "other" stem and lyric timing from the vocals
    if stems and not pipeline.demucs_available():
        _add_warning(song_id, "Demucs not installed (pip install demucs): chords are from the full mix")
    elif stems:
        stage("separating")
        try:
            from .separate import separate
            stems_dir = _dir(song_id) / "stems"
            _reuse_old_stems(meta, audio, stems_dir)
            separate(audio, out_dir=stems_dir)
            stage("refining")
            _save_chords(song_id, meta, pipeline.analyze(audio, stems=stems, stems_dir=stems_dir))
            if want_lyrics:
                _realign_lyrics(song_id)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            _add_warning(song_id, f"Stem separation failed, showing full-mix results ({type(e).__name__}: {e})")

    _write_meta(song_id, stage="done", refining=False, finished_at=time.time())


def _enqueue(song_id: str) -> None:
    _write_meta(song_id, status="queued", stage="queued", error=None)
    _executor.submit(_run_job, song_id)


def _create_entry(data: bytes, filename: str, stems: str = "default", language: str | None = None,
                  lyrics: bool = True, title: str | None = None) -> tuple[str, bool]:
    """Store an upload in the library and queue it. Returns (id, created)."""
    song_id = hashlib.sha1(data).hexdigest()[:12]
    d = LIBRARY / song_id
    if (d / "meta.json").exists():
        return song_id, False
    d.mkdir(parents=True, exist_ok=True)
    (d / f"audio{Path(filename).suffix.lower()}").write_bytes(data)
    auto_title, artist = clean_title(filename)
    _write_meta(song_id, id=song_id, filename=filename, title=title or auto_title, artist=artist,
                stems=stems, language_hint=language, lyrics=lyrics, uploaded_at=time.time(),
                lyrics_status="pending")
    _enqueue(song_id)
    return song_id, True


def import_folder(folder: Path) -> int:
    """Add every audio file in `folder` that isn't in the library yet (matched by content)."""
    added = 0
    for f in sorted(Path(folder).iterdir()) if Path(folder).is_dir() else []:
        if f.suffix.lower() in ALLOWED_EXT and f.stat().st_size <= MAX_UPLOAD_MB * 1024 * 1024:
            _, created = _create_entry(f.read_bytes(), f.name)
            added += created
    return added


def _resume_unfinished() -> None:
    """If the server was stopped mid-analysis, pick those songs up again."""
    LIBRARY.mkdir(parents=True, exist_ok=True)
    for meta_file in sorted(LIBRARY.glob("*/meta.json")):
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if meta.get("status") in ("queued", "running") or meta.get("refining"):
            _enqueue(meta["id"])
        elif meta.get("status") == "done":
            _queue_word_timing(meta["id"])      # songs analysed before word timing existed


@asynccontextmanager
async def _lifespan(_app):
    _resume_unfinished()
    folder = os.environ.get("CHORDSCOPE_IMPORT")       # set by scripts/serve.py --import-folder
    if folder:
        n = import_folder(Path(folder))
        if n:
            print(f"  added {n} song(s) from {folder}")
    yield


app = FastAPI(title="chordscope", version="1.0", lifespan=_lifespan,
              description="Upload a song, get its chords over the lyrics, with a capo suggestion.")


def _busy(meta: dict) -> bool:
    return meta.get("status") in ("queued", "running") or bool(meta.get("refining"))


# --------------------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------------------
@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "default_stems": pipeline.DEFAULT_STEMS, "demucs": pipeline.demucs_available(),
            "whisper": lyrics_mod.whisper_available(), "lyrics_model": LYRICS_MODEL}


@app.post("/api/songs", status_code=202)
async def upload_song(file: UploadFile = File(...), stems: str = Form("default"),
                      title: str | None = Form(None), language: str = Form("auto"),
                      lyrics: bool = Form(True)) -> JSONResponse:
    """Upload an audio file. Returns at once; analysis runs in the background."""
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(415, f"unsupported file type '{ext}'. Use one of {sorted(ALLOWED_EXT)}")
    if stems not in STEM_CHOICES:
        raise HTTPException(422, f"stems must be one of {list(STEM_CHOICES)}")

    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"file larger than {MAX_UPLOAD_MB} MB")
    if len(data) == 0:
        raise HTTPException(400, "empty file")

    lang = None if language in ("", "auto") else language
    song_id, created = _create_entry(data, file.filename or f"song{ext}", stems, lang, lyrics, title)
    if created:
        return JSONResponse(_public(_read_meta(song_id)), status_code=202)
    meta = _read_meta(song_id)
    same = meta.get("stems", "default") == stems and meta.get("language_hint") == lang
    if _busy(meta) or (meta.get("status") == "done" and same):
        return JSONResponse(_public(meta), status_code=200)   # already have it
    _write_meta(song_id, stems=stems, language_hint=lang, lyrics=lyrics)
    _enqueue(song_id)
    return JSONResponse(_public(_read_meta(song_id)), status_code=202)


@app.get("/api/songs")
def list_songs() -> list[dict]:
    """All songs in the library, newest first."""
    with _lock:
        metas = [json.loads(f.read_text(encoding="utf-8")) for f in LIBRARY.glob("*/meta.json")]
    return [_public(m) for m in sorted(metas, key=lambda m: -m.get("uploaded_at", 0))]


@app.get("/api/songs/{song_id}")
def song_status(song_id: str) -> dict:
    return _public(_read_meta(song_id))


def _current_lyrics(song_id: str) -> dict | None:
    d = _dir(song_id)
    return _read_json(d / "lyrics_edit.json") or _read_json(d / "lyrics.json")


@app.get("/api/songs/{song_id}/result")
def song_result(song_id: str) -> JSONResponse:
    """
    Everything the player needs: chords, lyrics and the chord sheet (chords placed over words).
    Available once the chords exist; while "refining" is true, better versions will follow.
    """
    meta = _read_meta(song_id)
    result = _read_json(_dir(song_id) / "result.json")
    if result is None:
        return JSONResponse({"detail": "not ready", **_public(meta)}, status_code=409)
    lyr = _current_lyrics(song_id)
    result["lyrics"] = lyr
    result["sheet"] = build_sheet(result["chords"], lyr["lines"] if lyr else None,
                                  tempo=result.get("tempo"), duration=result.get("duration"))
    result["display_chords"] = clean_chords(result["chords"], result.get("tempo"))
    result["meta"] = _public(meta)
    return JSONResponse(result)


@app.put("/api/songs/{song_id}/lyrics")
def edit_lyrics(song_id: str, payload: dict = Body(...)) -> dict:
    """
    Save corrected lyrics. Body: {"lines": [{"start": s, "end": e, "text": "..."}]}.
    Lines whose text didn't change keep Whisper's word timings; edited lines get new word timings
    spread across the line. Corrections are kept even if the song is analysed again.
    """
    lines_in = payload.get("lines")
    if not isinstance(lines_in, list):
        raise HTTPException(422, "expected {'lines': [...]}")
    _read_meta(song_id)
    old = _current_lyrics(song_id) or {"lines": [], "language": None}
    old_by_text = {(round(ln["start"], 2), " ".join(w["text"] for w in ln["words"])): ln for ln in old["lines"]}
    new_lines = []
    for ln in lines_in:
        try:
            start, end, text = float(ln["start"]), float(ln["end"]), str(ln["text"]).strip()
        except (KeyError, TypeError, ValueError):
            raise HTTPException(422, "each line needs start, end and text")
        if not text or end <= start:
            continue
        kept = old_by_text.get((round(start, 2), " ".join(text.split())))
        new_lines.append(kept or {"start": start, "end": end, "words": lyrics_mod.retime_line(start, end, text)})
    new_lines.sort(key=lambda ln: ln["start"])
    edited = {**old, "lines": new_lines, "edited": True}
    _write_json(_dir(song_id) / "lyrics_edit.json", edited)
    _write_meta(song_id, lyrics_edited=True, lyrics_status="done")
    return {"ok": True, "lines": len(new_lines)}


@app.post("/api/songs/{song_id}/lyrics/search")
def search_lyrics(song_id: str, payload: dict = Body(default={})) -> dict:
    """Look the lyrics up again, e.g. with a corrected title or artist. Body: {title, artist}."""
    meta = _read_meta(song_id)
    title = (payload.get("title") or meta.get("title") or "").strip()
    artist = (payload.get("artist") or "").strip() or None
    found = _lookup_lyrics(song_id, title, artist)
    m = _read_meta(song_id)
    return {"found": found, "match": m.get("lyrics_match"), "status": m.get("lyrics_status")}


@app.put("/api/songs/{song_id}/lyrics/text")
def paste_lyrics(song_id: str, payload: dict = Body(...)) -> dict:
    """
    Use lyrics you pasted. Body: {"text": "..."}. LRC with [mm:ss.xx] times is used as is (offset
    fitted to the vocals); plain text is spread over the parts where someone sings.
    """
    text = str(payload.get("text") or "").strip()
    if not text:
        raise HTTPException(422, "paste some lyrics first")
    _read_meta(song_id)
    synced = lrc.is_lrc(text)
    lines = lrc.parse_lrc(text, _duration(song_id)) if synced else []
    lyr = {"source": "your lyrics", "provider": "pasted", "synced": synced, "plain": None if synced else text,
           "raw_lines": lines, "lines": lines, "language": None, "offset": 0.0, "edited": False}
    lyr = _align(song_id, lyr)
    _save_lyrics(song_id, lyr, clear_edits=True)
    _queue_word_timing(song_id)
    return {"ok": True, "lines": len(lyr["lines"]), "synced": synced}


@app.post("/api/songs/{song_id}/lyrics/transcribe", status_code=202)
def transcribe_lyrics(song_id: str) -> dict:
    """Write the lyrics down with Whisper (slow; for songs that aren't in the lyrics database)."""
    meta = _read_meta(song_id)
    if _busy(meta):
        raise HTTPException(409, "already working on this song")
    _write_meta(song_id, lyrics_status="queued", refining=True, stage="queued")
    _executor.submit(_transcribe_job, song_id)
    return _public(_read_meta(song_id))


@app.delete("/api/songs/{song_id}/lyrics/edits", status_code=204)
def revert_lyrics(song_id: str) -> None:
    """Throw away corrections and go back to Whisper's lyrics."""
    _read_meta(song_id)
    (_dir(song_id) / "lyrics_edit.json").unlink(missing_ok=True)
    _write_meta(song_id, lyrics_edited=False)


@app.patch("/api/songs/{song_id}")
def rename_song(song_id: str, payload: dict = Body(...)) -> dict:
    updates = {k: str(v).strip() for k, v in payload.items() if k in ("title", "artist") and v is not None}
    _read_meta(song_id)
    return _public(_write_meta(song_id, **updates))


@app.get("/api/songs/{song_id}/audio")
def song_audio(song_id: str) -> FileResponse:
    """The original audio. FileResponse handles HTTP Range, so the player can seek."""
    _read_meta(song_id)
    path = _audio_file(song_id)
    media = {".mp3": "audio/mpeg", ".wav": "audio/wav", ".flac": "audio/flac",
             ".ogg": "audio/ogg", ".m4a": "audio/mp4"}[path.suffix.lower()]
    return FileResponse(path, media_type=media)


@app.post("/api/songs/{song_id}/reanalyze", status_code=202)
def reanalyze(song_id: str, stems: str = Form("default"), language: str = Form("auto")) -> dict:
    """Run the analysis again, e.g. with different stems or a fixed lyrics language."""
    if stems not in STEM_CHOICES:
        raise HTTPException(422, f"stems must be one of {list(STEM_CHOICES)}")
    meta = _read_meta(song_id)
    if _busy(meta):
        raise HTTPException(409, "already being analysed")
    _write_meta(song_id, stems=stems, language_hint=None if language in ("", "auto") else language)
    _enqueue(song_id)
    return _public(_read_meta(song_id))


@app.delete("/api/songs/{song_id}", status_code=204)
def delete_song(song_id: str) -> None:
    meta = _read_meta(song_id)
    if _busy(meta):
        raise HTTPException(409, "can't delete while it's being analysed")
    shutil.rmtree(_dir(song_id))


# --------------------------------------------------------------------------------------
# The web app (static files in src/chordscope/web/)
# --------------------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})


@app.middleware("http")
async def _no_stale_web_files(request, call_next):
    """Make browsers check for a newer app.js/style.css instead of reusing an old cached copy."""
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
