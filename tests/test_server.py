"""
Tests for the Day 5 backend. Run from the repo root:   python -m pytest tests -v

Uses a temporary library folder, so your real data/library is never touched.
"""

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from chordscope import lrc  # noqa: E402
from chordscope import lyrics as lyrics_mod  # noqa: E402
from chordscope import pipeline, server  # noqa: E402

CLIP = ROOT / "data" / "test_audio" / "pop_C_G_Am_F.wav"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Server with a temporary library. Demucs is switched off (full mix only) so tests are fast."""
    monkeypatch.setattr(server, "LIBRARY", tmp_path / "library")
    monkeypatch.setattr(pipeline, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(pipeline, "DEFAULT_STEMS", None)
    monkeypatch.setattr(lyrics_mod, "whisper_available", lambda: False)
    monkeypatch.setattr(lrc, "find_lyrics", lambda *a, **k: None)     # no network in tests
    with TestClient(server.app) as c:
        yield c


def upload(client, path=CLIP, **form):
    with open(path, "rb") as f:
        return client.post("/api/songs", files={"file": (path.name, f, "audio/wav")}, data=form)


def wait_done(client, song_id, timeout=120):
    t = time.time()
    while time.time() - t < timeout:
        s = client.get(f"/api/songs/{song_id}").json()
        if s["status"] == "error" or (s["status"] == "done" and not s.get("refining")):
            return s
        time.sleep(0.3)
    raise TimeoutError(s)


def test_health(client):
    assert client.get("/api/health").json()["ok"] is True


def test_upload_analyse_and_fetch(client):
    if not CLIP.exists():
        pytest.skip("run scripts/make_test_audio.py first")
    r = upload(client)
    assert r.status_code == 202
    song = r.json()
    assert song["status"] in ("queued", "running", "done")

    # result isn't available until the job finishes
    early = client.get(f"/api/songs/{song['id']}/result")
    assert early.status_code in (200, 409)

    done = wait_done(client, song["id"])
    assert done["status"] == "done", done
    assert done["key"] == "C major"

    res = client.get(f"/api/songs/{song['id']}/result").json()
    names = [c["name"] for c in res["chords"] if c["end"] - c["start"] > 1]
    assert names[:4] == ["C", "G", "Am", "F"]
    assert res["source"] == CLIP.name

    # listed in the library
    assert [s["id"] for s in client.get("/api/songs").json()] == [song["id"]]


def test_same_file_twice_is_deduplicated(client):
    if not CLIP.exists():
        pytest.skip("run scripts/make_test_audio.py first")
    a = upload(client).json()
    wait_done(client, a["id"])
    b = upload(client)
    assert b.status_code == 200 and b.json()["id"] == a["id"]


def test_audio_streams_with_range(client):
    if not CLIP.exists():
        pytest.skip("run scripts/make_test_audio.py first")
    song = upload(client).json()
    full = client.get(f"/api/songs/{song['id']}/audio")
    assert full.status_code == 200 and full.content == CLIP.read_bytes()
    part = client.get(f"/api/songs/{song['id']}/audio", headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100
    wait_done(client, song["id"])


def test_rejects_bad_input(client, tmp_path):
    txt = tmp_path / "notes.txt"
    txt.write_text("not audio")
    assert upload(client, txt).status_code == 415
    if CLIP.exists():
        assert upload(client, stems="banana").status_code == 422
    assert client.get("/api/songs/../../etc").status_code == 404
    assert client.get("/api/songs/doesnotexist").status_code == 404


def test_corrupt_audio_reports_error(client, tmp_path):
    bad = tmp_path / "broken.mp3"
    bad.write_bytes(b"this is not an mp3" * 100)
    song = upload(client, bad).json()
    done = wait_done(client, song["id"])
    assert done["status"] == "error" and done["error"]


def test_delete(client):
    if not CLIP.exists():
        pytest.skip("run scripts/make_test_audio.py first")
    song = upload(client).json()
    wait_done(client, song["id"])
    assert client.delete(f"/api/songs/{song['id']}").status_code == 204
    assert client.get(f"/api/songs/{song['id']}").status_code == 404


# --------------------------------------------------------------------------------------
# Staged analysis (chords -> lyrics lookup -> Demucs -> refined chords + lyric timing). The slow
# and networked parts are replaced by stand-ins so these tests are fast and offline.
# --------------------------------------------------------------------------------------
FAKE_LRC = "[00:01.00] hello from the database\n[00:04.00] second line here\n[00:08.00] the end"


def fake_result(label, stems):
    return {"version": 1, "source": "x", "duration": 10.0, "tempo": 100.0,
            "key": {"name": "C major", "tonic": 0, "mode": "maj"},
            "settings": {"stems": list(stems) if stems else None}, "beats": [],
            "chords": [{"start": 0, "end": 10, "label": label, "name": "x"}],
            "capo": [{"capo": 0, "difficulty": 0, "shapes": {}}]}


def fake_record(synced=True):
    return {"id": 1, "trackName": "Song", "artistName": "Artist", "albumName": "A", "duration": 10,
            "instrumental": False, "plainLyrics": "hello from the database\nsecond line here\nthe end",
            "syncedLyrics": FAKE_LRC if synced else None}


def fake_whisper(audio, model_size=None, language=None, source_label="", use_cache=True):
    words = [{"text": w, "start": 1 + i * 0.5, "end": 1.4 + i * 0.5, "p": 0.9}
             for i, w in enumerate(["heard", "by", "whisper"])]
    return {"source": f"whisper on {source_label}", "language": "en", "language_probability": 1.0,
            "lines": [{"start": 1, "end": 2.4, "words": words}], "edited": False}


@pytest.fixture()
def staged(tmp_path, monkeypatch):
    from chordscope import separate as sep
    monkeypatch.setattr(server, "LIBRARY", tmp_path / "library")
    monkeypatch.setattr(pipeline, "DEFAULT_STEMS", ("other",))
    monkeypatch.setattr(pipeline, "demucs_available", lambda: True)
    monkeypatch.setattr(lyrics_mod, "whisper_available", lambda: True)
    monkeypatch.setattr(lyrics_mod, "transcribe", fake_whisper)
    state = {"sep_fail": False, "delay": 0.3, "record": fake_record(), "lookups": []}

    def fake_find(title, artist=None, duration=None, album=None):
        state["lookups"].append((title, artist))
        if state["record"] == "offline":
            raise OSError("network down")
        return state["record"]

    def fake_analyze(path, stems="default", **kw):
        return fake_result("A:min" if stems else "C:maj", stems)

    def fake_separate(path, **kw):
        time.sleep(state["delay"])
        if state["sep_fail"]:
            raise RuntimeError("demucs exploded")
        return {"vocals": Path(path), "other": Path(path)}

    monkeypatch.setattr(lrc, "find_lyrics", fake_find)
    monkeypatch.setattr(pipeline, "analyze", fake_analyze)
    monkeypatch.setattr(sep, "separate", fake_separate)
    with TestClient(server.app) as c:
        yield c, state, tmp_path


def _song(tmp_path, n):
    f = tmp_path / f"Artist - Song {n} (Official Video).wav"
    f.write_bytes(b"RIFF" + bytes([n]) * 1000)
    return f


def _line_texts(res):
    return [" ".join(w["text"] for w in b["words"]) for b in res["sheet"] if b["type"] == "line"]


def test_staged_chords_then_lyrics_then_stems(staged):
    client, state, tmp = staged
    state["delay"] = 1.0
    song = upload(client, _song(tmp, 1)).json()
    t = time.time()
    while client.get(f"/api/songs/{song['id']}/result").status_code != 200:
        assert time.time() - t < 10; time.sleep(0.05)
    first = client.get(f"/api/songs/{song['id']}/result").json()
    assert first["chords"][0]["label"] == "C:maj" and first["meta"]["refining"] is True

    done = wait_done(client, song["id"])
    assert done["result_stems"] == ["other"] and not done.get("warnings")
    assert done["lyrics_status"] == "done" and done["lyrics_source"] == "LRCLIB"
    assert state["lookups"] == [("Song 1", "Artist")]
    final = client.get(f"/api/songs/{song['id']}/result").json()
    assert final["chords"][0]["label"] == "A:min"
    assert _line_texts(final) == ["hello from the database", "second line here", "the end"]


def test_title_cleaned_from_filename(staged):
    client, state, tmp = staged
    song = upload(client, _song(tmp, 2)).json()
    assert song["title"] == "Song 2" and song["artist"] == "Artist"
    wait_done(client, song["id"])
    r = client.patch(f"/api/songs/{song['id']}", json={"title": "Better Name"})
    assert r.json()["title"] == "Better Name"


def test_separation_failure_keeps_full_mix_results(staged):
    client, state, tmp = staged
    state["sep_fail"] = True
    song = upload(client, _song(tmp, 3)).json()
    done = wait_done(client, song["id"])
    assert done["status"] == "done" and any("demucs exploded" in w for w in done["warnings"])
    res = client.get(f"/api/songs/{song['id']}/result").json()
    assert res["chords"][0]["label"] == "C:maj" and res["lyrics"]["source"] == "LRCLIB"


def test_not_found_then_search_then_paste(staged):
    client, state, tmp = staged
    state["record"] = None
    song = upload(client, _song(tmp, 4), stems="none").json()
    done = wait_done(client, song["id"])
    assert done["lyrics_status"] == "not_found"
    assert client.get(f"/api/songs/{song['id']}/result").json()["lyrics"] is None

    # search again with a better title
    state["record"] = fake_record()
    r = client.post(f"/api/songs/{song['id']}/lyrics/search", json={"title": "Real Title", "artist": "Real Band"}).json()
    assert r["found"] is True and state["lookups"][-1] == ("Real Title", "Real Band")
    assert _line_texts(client.get(f"/api/songs/{song['id']}/result").json())[0] == "hello from the database"

    # paste LRC: used with its own timings
    client.put(f"/api/songs/{song['id']}/lyrics/text", json={"text": "[00:02.00] pasted one\n[00:05.00] pasted two\n[00:07.00] three"})
    res = client.get(f"/api/songs/{song['id']}/result").json()
    assert _line_texts(res) == ["pasted one", "pasted two", "three"]
    assert res["lyrics"]["lines"][0]["start"] == 2.0 and res["meta"]["lyrics_source"] == "your lyrics"

    # paste plain text: spread over the song
    client.put(f"/api/songs/{song['id']}/lyrics/text", json={"text": "[Verse]\nfirst plain line\nsecond plain line"})
    lines = client.get(f"/api/songs/{song['id']}/result").json()["lyrics"]["lines"]
    assert [len(ln["words"]) for ln in lines] == [3, 3] and lines[0]["start"] < lines[1]["start"]
    assert client.put(f"/api/songs/{song['id']}/lyrics/text", json={"text": "  "}).status_code == 422


def test_offline_lookup_gives_a_warning(staged):
    client, state, tmp = staged
    state["record"] = "offline"
    song = upload(client, _song(tmp, 5), stems="none").json()
    done = wait_done(client, song["id"])
    assert done["status"] == "done" and done["lyrics_status"] == "error"
    assert any("lyrics database" in w for w in done["warnings"])


def test_plain_record_gets_estimated_timing(staged):
    client, state, tmp = staged
    state["record"] = fake_record(synced=False)
    song = upload(client, _song(tmp, 6), stems="none").json()
    wait_done(client, song["id"])
    res = client.get(f"/api/songs/{song['id']}/result").json()
    assert "estimated" in res["meta"]["lyrics_source"] and len(_line_texts(res)) == 3


def test_transcribe_on_demand_only(staged, monkeypatch):
    client, state, tmp = staged
    calls = []
    monkeypatch.setattr(lyrics_mod, "transcribe", lambda audio, **kw: calls.append(kw.get("source_label")) or fake_whisper(audio, **kw))
    state["record"] = None
    song = upload(client, _song(tmp, 7), stems="none").json()
    wait_done(client, song["id"])
    assert calls == []                                   # Whisper never runs by itself
    assert client.post(f"/api/songs/{song['id']}/lyrics/transcribe").status_code == 202
    done = wait_done(client, song["id"])
    assert calls == ["full mix"] and done["lyrics_status"] == "done"
    assert _line_texts(client.get(f"/api/songs/{song['id']}/result").json()) == ["heard by whisper"]


def test_edit_and_revert_lyrics(staged):
    client, state, tmp = staged
    song = upload(client, _song(tmp, 8), stems="none").json()
    wait_done(client, song["id"])
    res = client.get(f"/api/songs/{song['id']}/result").json()
    ln = res["lyrics"]["lines"][0]
    keep = {"start": ln["start"], "end": ln["end"], "text": " ".join(w["text"] for w in ln["words"])}
    new = {"start": 3.0, "end": 3.9, "text": "a brand new line"}
    r = client.put(f"/api/songs/{song['id']}/lyrics", json={"lines": [new, keep]})
    assert r.status_code == 200 and r.json()["lines"] == 2
    res2 = client.get(f"/api/songs/{song['id']}/result").json()
    lines = res2["lyrics"]["lines"]
    assert lines[0]["words"] == ln["words"]                        # unchanged line kept its timings
    assert [w["text"] for w in lines[1]["words"]] == ["a", "brand", "new", "line"]
    assert res2["meta"]["lyrics_edited"] is True
    assert client.delete(f"/api/songs/{song['id']}/lyrics/edits").status_code == 204
    assert client.get(f"/api/songs/{song['id']}/result").json()["lyrics"]["lines"] == res["lyrics"]["lines"]
    assert client.put(f"/api/songs/{song['id']}/lyrics", json={"nope": 1}).status_code == 422


def test_choose_no_stems_skips_demucs(staged):
    client, state, tmp = staged
    state["sep_fail"] = True
    song = upload(client, _song(tmp, 9), stems="none").json()
    done = wait_done(client, song["id"])
    assert done["status"] == "done" and not done.get("warnings") and done["result_stems"] is None


def test_web_app_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "chordscope" in r.text


def test_clean_title_examples():
    assert server.clean_title("Green Day - Boulevard of Broken Dreams (Official Audio).mp3") == \
        ("Boulevard of Broken Dreams", "Green Day")
    assert server.clean_title("3 Idiots - Give Me Some Sunshine (Lyrics Video) Aamir Khan , R.Madhavan.mp3") == \
        ("Give Me Some Sunshine", "3 Idiots")
    assert server.clean_title("Summer of 69 (Official Version).mp3") == ("Summer of 69", None)


def test_import_folder_adds_each_song_once(client, tmp_path):
    folder = tmp_path / "songs"
    folder.mkdir()
    for n in range(2):
        (folder / f"Band - Track {n}.wav").write_bytes(b"RIFF" + bytes([n + 10]) * 500)
    (folder / "notes.txt").write_text("not audio")
    assert server.import_folder(folder) == 2
    assert server.import_folder(folder) == 0           # already in the library
    titles = sorted(s["title"] for s in client.get("/api/songs").json())
    assert titles == ["Track 0", "Track 1"]


def test_old_stems_are_reused(tmp_path, monkeypatch):
    from chordscope import separate as sep
    old_dir = tmp_path / "old_stems"
    monkeypatch.setattr(sep, "STEMS_DIR", old_dir)
    old = sep.stem_paths(Path("My Song (Official Audio).mp3"), old_dir)
    old["other"].parent.mkdir(parents=True)
    for s, p in old.items():
        p.write_bytes(s.encode())
    new_dir = tmp_path / "lib" / "stems"
    server._reuse_old_stems({"filename": "My Song (Official Audio).mp3"}, Path("audio.mp3"), new_dir)
    copied = sep.stem_paths(Path("audio.mp3"), new_dir)
    assert all(p.read_bytes() == s.encode() for s, p in copied.items())
