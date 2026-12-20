"""
Build the online demo: a static copy of the chordscope page that runs on GitHub Pages, with no server.

    python scripts/build_demo.py            # writes docs/index.html, docs/demo/..., docs/fonts/...

What it does
  1. Makes the demo song: synthetic guitar, bass and drums (scripts/make_test_audio.py) playing
     Am F C G, plus original placeholder lyrics. Nothing copyrighted goes into the demo.
  2. Analyses it with the real pipeline and asks the real API for its answers (/api/health,
     /api/songs, /api/songs/<id>/result), saving each one as a JSON file under docs/demo/.
  3. Copies the web page into docs/ with relative paths and <html data-demo>, which switches the
     page to read those files and hides upload, edit and delete.

Then push the repo and turn on GitHub Pages for the docs/ folder (see the README).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import make_test_audio as synth  # noqa: E402
from chordscope import lrc, pipeline, server  # noqa: E402

SONG_ID = "demo0song01"
BPM = 84
PROGRESSION = ([("A:min", 4), ("F:maj", 4), ("C:maj", 4), ("G:maj", 4)] * 4
               + [("F:maj", 4), ("G:maj", 4), ("A:min", 4), ("A:min", 4)])
# original placeholder lyrics, written for this demo
LYRICS = ["Paper lanterns drifting on the river", "every one a wish we never said",
          "Hold the light a little longer", "till the morning paints the water red",
          "We were singing on the old stone bridge", "counting every star above the town",
          "If the night is only borrowed", "I will give it back without a sound"]


def make_song(lib: Path) -> Path:
    d = lib / SONG_ID
    d.mkdir(parents=True)
    y, _labels = synth.render_hard(PROGRESSION, BPM, np.random.default_rng(11))
    sf.write(d / "audio.wav", y, synth.SR)
    res = pipeline.analyze(d / "audio.wav", stems=None, use_cache=False)
    res["source"] = "Paper Lanterns (demo).wav"
    (d / "result.json").write_text(json.dumps(res))

    beat = 60 / BPM
    bar = 4 * beat
    lines = []
    for i, text in enumerate(LYRICS):                 # one line every two bars, from bar 2
        t0 = (2 + 2 * i) * bar + 0.25 * beat
        t1 = t0 + 2 * bar - 0.6 * beat
        words = text.split()
        edges = np.linspace(t0, t1, len(words) + 1)
        ws = [{"text": w, "start": round(float(edges[j]), 3), "end": round(float(edges[j + 1] - 0.05), 3), "p": 1.0}
              for j, w in enumerate(words)]
        lines.append({"start": ws[0]["start"], "end": ws[-1]["end"], "words": ws})
    (d / "lyrics.json").write_text(json.dumps({"source": "demo", "provider": "demo", "lines": lines, "edited": False}))

    now = time.time()
    meta = {"id": SONG_ID, "filename": "Paper Lanterns (demo).wav", "title": "Paper Lanterns",
            "artist": "chordscope demo", "status": "done", "stage": "done", "refining": False, "warnings": [],
            "stems": "default", "uploaded_at": now, "finished_at": now, "lyrics_status": "done",
            "lyrics_source": "demo", "language": "en", "key": res["key"]["name"], "duration": res["duration"],
            "tempo": res["tempo"], "capo": res["capo"][0]["capo"], "result_stems": None}
    (d / "meta.json").write_text(json.dumps(meta))
    return d


def encode_mp3(wav: Path, out: Path) -> Path:
    """MP3 plays everywhere and is ~10x smaller than WAV. Falls back to WAV without lameenc."""
    y, sr = sf.read(wav, dtype="int16")
    try:
        import lameenc
    except ImportError:
        out = out.with_suffix(".wav")
        shutil.copyfile(wav, out)
        return out
    enc = lameenc.Encoder()
    enc.set_bit_rate(128)
    enc.set_in_sample_rate(sr)
    enc.set_channels(1 if y.ndim == 1 else y.shape[1])
    enc.set_quality(2)
    out.write_bytes(enc.encode(y.tobytes()) + enc.flush())
    return out


def build(out_dir: Path) -> None:
    web = Path(server.__file__).parent / "web"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        server.LIBRARY = tmp / "library"
        pipeline.CACHE_DIR = tmp / "cache"
        pipeline.DEFAULT_STEMS = None
        lrc.find_lyrics = lambda *a, **k: None          # no network while building
        song_dir = make_song(server.LIBRARY)

        from fastapi.testclient import TestClient
        demo = out_dir / "demo"
        shutil.rmtree(demo, ignore_errors=True)
        (demo / "songs" / SONG_ID).mkdir(parents=True)
        audio = encode_mp3(song_dir / "audio.wav", demo / "songs" / SONG_ID / "audio.mp3")

        with TestClient(server.app) as client:
            def save(api_path: str, rel: str, patch=None):
                r = client.get(api_path)
                r.raise_for_status()
                data = r.json()
                if patch:
                    data = patch(data)
                (demo / rel).write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
                return data

            save("/api/health", "health.json")
            save("/api/songs", "songs.json",
                 lambda songs: [dict(s, demo_audio=f"demo/songs/{s['id']}/{audio.name}") for s in songs])
            res = save(f"/api/songs/{SONG_ID}/result", f"songs/{SONG_ID}/result.json")

    # the page itself, with relative paths so it works under <user>.github.io/<repo>/
    html = (web / "index.html").read_text(encoding="utf-8")
    html = html.replace('<html lang="en">', '<html lang="en" data-demo>').replace('"/static/', '"')
    html = html.replace("<title>chordscope</title>", "<title>chordscope: online demo</title>")
    (out_dir / "index.html").write_text(html, encoding="utf-8")
    for name in ("app.js", "style.css"):
        shutil.copyfile(web / name, out_dir / name)
    shutil.rmtree(out_dir / "fonts", ignore_errors=True)
    shutil.copytree(web / "fonts", out_dir / "fonts")
    (out_dir / ".nojekyll").write_text("")          # serve files as they are

    size = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / 1e6
    print(f"demo written to {out_dir}  ({size:.1f} MB)  key {res['key']['name']}, "
          f"{len(res['display_chords'])} chords, {len(res['lyrics']['lines'])} lyric lines")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "docs", help="output folder (default: docs/)")
    build(ap.parse_args().out)
