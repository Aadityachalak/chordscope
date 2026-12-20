"""
Start the chordscope web app.

Usage (repo root, .venv active):
    python scripts/serve.py                              # http://127.0.0.1:8000  (API docs at /docs)
    python scripts/serve.py --open                       # also open it in the browser
    python scripts/serve.py --import-folder data/songs   # add new songs from a folder at startup
    python scripts/serve.py --log-file logs/server.txt   # keep a copy of the log
    python scripts/serve.py --reload                     # restart when code changes (development)

On Windows, double-clicking start_chordscope.bat does all of this.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")  # for --reload


class _Tee:
    """Write to the console and a log file at the same time."""

    def __init__(self, stream, path: Path):
        self.stream, self.file = stream, open(path, "a", encoding="utf-8", buffering=1)

    def write(self, s):
        self.stream.write(s)
        self.file.write(s)
        return len(s)

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def isatty(self):
        return False


def _open_when_ready(url: str) -> None:
    import urllib.request
    for _ in range(60):
        try:
            urllib.request.urlopen(url + "api/health", timeout=1)
            webbrowser.open(url)
            return
        except Exception:  # noqa: BLE001 - server not up yet
            time.sleep(0.5)


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = only this computer can connect")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--open", action="store_true", help="open the app in the browser once it's running")
    ap.add_argument("--import-folder", default=None,
                    help="add audio files from this folder to the library at startup (skips ones already added)")
    ap.add_argument("--log-file", default=None)
    ap.add_argument("--reload", action="store_true")
    args = ap.parse_args()

    if args.log_file:
        log = Path(args.log_file)
        log.parent.mkdir(parents=True, exist_ok=True)
        sys.stdout, sys.stderr = _Tee(sys.stdout, log), _Tee(sys.stderr, log)
        print(f"\n===== chordscope started {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
    if args.import_folder:
        os.environ["CHORDSCOPE_IMPORT"] = str(Path(args.import_folder).resolve())

    url = f"http://{args.host}:{args.port}/"
    print(f"\n  chordscope is running at {url}")
    print("  Leave this window open while you use it. Close it (or press Ctrl+C) to stop.\n")
    if args.open:
        threading.Thread(target=_open_when_ready, args=(url,), daemon=True).start()
    uvicorn.run("chordscope.server:app", host=args.host, port=args.port, reload=args.reload,
                reload_dirs=[str(ROOT / "src")] if args.reload else None, log_level="warning")


if __name__ == "__main__":
    main()
