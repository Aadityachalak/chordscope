# chordscope

Add a song and get its lyrics with the chords to play above each word, synced to the music,
with a capo suggestion and chord diagrams. Everything runs on your own computer.

**[Try the online demo](https://aadityachalak.github.io/chordscope/)**: the real app playing a made-up demo song
in your browser. Analysing your own songs needs the app on your computer (below).

![chordscope playing a song: chords above the lyrics, the current line highlighted, the chord lane at the bottom](docs/screenshot.png)

*The demo song above is synthetic with made-up lyrics. Real songs work the same way.*

## What it does

- **Chords from the audio.** Chroma features, 24 chord templates, an HMM decoded with Viterbi, a key prior.
  No chord website is involved: it listens to the file.
- **Lyrics with timings.** Looked up on [LRCLIB](https://lrclib.net), a free and open lyrics database, which
  has the time every line starts for many songs. The timing is then lined up with where singing is heard in
  your recording (YouTube versions often have a longer intro), and every word is force-aligned to the
  separated vocals so each chord sits above the word where it really changes.
  Not found? Search with another title/artist or paste the lyrics; transcribing with Whisper is a last resort.
- **Plays along.** The current line, word and chord are highlighted, the page scrolls itself, and a chord lane
  shows what's coming. Click any line or chord to jump there. Slow it to 60% to practise.
- **Capo suggestions.** Picks the capo position with the easiest shapes (Boulevard of Broken Dreams: capo 1,
  Em G D A, the same as published chord sheets). Switching the capo renames every chord and diagram.
- **Fix the lyrics.** Edit any line's words and start time, or shift every line earlier/later; corrections are kept.
- **Gets better while you play.** Chords and lyrics appear within a minute. Then Demucs separates vocals from
  guitar, the chords are redone on the guitar part, and the lyric timing is fitted to the vocals.

## Start it (Windows)

Double-click **`start_chordscope.bat`**. It installs anything missing, adds any new songs in
`data\songs`, and opens the app at <http://127.0.0.1:8000>. Close the black window to stop.

The first time takes a while: packages (a few GB, mostly PyTorch for Demucs). After that it starts in seconds.
Looking up lyrics needs an internet connection; everything else runs offline.

To add songs, drag an MP3 onto the page, or put files in `data\songs` and restart.

**How long a new song takes** on a laptop CPU: chords and lyrics ~1 min, Demucs ~15 min.
You can play along from the first minute; the page updates itself as the better results arrive.

### Other systems / manual start

```bash
python3.11 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/serve.py --open --import-folder data/songs
```

Needs Python 3.10 or 3.11 and ffmpeg.

## How it works

```mermaid
flowchart LR
    A[MP3 upload] --> B[chords from full mix<br/>features.py, templates.py, hmm.py, key.py]
    B --> S[(data/library/&lt;id&gt;)]
    A --> C[LRCLIB lookup<br/>lrc.py]
    C --> S
    A --> D[Demucs<br/>separate.py]
    D -- other stem --> B2[chords again] --> S
    D -- vocals stem --> C2[fit lyric timing<br/>+ align every word<br/>align.py] --> S
    S --> E[sheet.py<br/>chord over word]
    E --> F[web app<br/>web/app.js]
```

| step | file | idea |
|---|---|---|
| chroma | `features.py` | CQT folded into 12 pitch classes, tuning-corrected, harmonic part only |
| templates | `templates.py` | 24 major/minor templates that include each note's overtones; cosine similarity |
| smoothing | `hmm.py` | HMM over 25 states, one observation per beat; **Viterbi** (dynamic programming) picks the best chord sequence |
| key | `key.py` | decode once, pick the key whose chords cover most time, decode again with out-of-key chords gently penalised |
| capo | `capo.py` | try capo 0-7, score shape difficulty weighted by time, add a small cost per fret |
| stems | `separate.py` | Demucs `htdemucs`; the `other` stem (guitars/keys) gave the best chords |
| lyrics | `lrc.py` | LRCLIB lookup (exact, then fuzzy by title and length), LRC parsing, time offset fitted by correlating lyric lines with vocal loudness, plain lyrics spread over the singing |
| word timing | `align.py` | forced alignment: Whisper is given the known lyrics and only finds *when* each word is sung (one encoder pass per 30 s, no decoding, ~25 s per song); lines that look wrong keep the estimate |
| transcription | `lyrics.py` | optional fallback: faster-whisper with word timestamps and hallucination filters |
| sheet | `sheet.py` | each chord change goes on the word being sung at that moment; gaps become instrumental rows of 4 bars |
| server | `server.py` | FastAPI, one background worker, staged results, everything stored on disk |
| app | `web/` | plain HTML/CSS/JS, no build step |

## Results

Full write-ups are in the notebooks (`notebooks/day1..day4`).

**Synthetic clips with exact labels** (`majmin` = % of time the chord is right, mir_eval):

| method | avg | chord segments (true: 56) |
|---|---|---|
| templates, frame by frame | 92.8% | 145 |
| + HMM / Viterbi | 93.3% | 55 |
| + key prior | **98.3%** | **56** |

**Real songs** (% of time on chords from the published chord sheet; key detection):

| settings | Summer of '69 | Boulevard | Sunshine | avg | keys right |
|---|---|---|---|---|---|
| Day 3 (frames, profile key) | 95.4 | 78.5 | 90.6 | 88.2 | 0 / 3 |
| beats, key from chords | 98.6 | 91.2 | 95.8 | 95.2 | 3 / 3 |
| **+ Demucs `other` stem (default)** | 99.8 | 95.3 | 98.8 | **98.0** | 3 / 3 |

Lessons along the way:
- Smoothing can't fix a *consistent* error (A minor read as A major because a bass note's 5th harmonic
  is a major third). Knowing the key did.
- The synthetic clips favoured choices that real songs broke: key detection from chroma profiles picked
  the key of the V chord on all three real songs; a key rule erased the B♭ major in Boulevard (minor keys
  now allow the major IV).
- The real-song metric is weaker than timed labels: a right chord at the wrong moment still counts.

## Project layout

```
start_chordscope.bat          one-click start (Windows)
src/chordscope/               the package (see "How it works")
src/chordscope/web/           the web app: index.html, style.css, app.js, fonts/
scripts/serve.py              start the web app
scripts/analyze.py            chord sheet in the terminal + JSON (no lyrics)
scripts/recognize.py          score the recognizer on labelled clips
scripts/separate.py           Demucs + full-mix vs stems comparison
scripts/make_test_audio.py    synthetic guitar clips with exact chord labels
scripts/build_demo.py         build the online demo into docs/ (GitHub Pages)
docs/                         the online demo site + README screenshots
notebooks/                    day-by-day explanations with plots
tests/                        pytest: server, sheet alignment, word timing, lyrics filters
data/songs/                   your MP3s (+ reference_chords.json for scoring)
data/library/                 songs added to the app (git-ignored)
```

Command-line tools:

```bash
python scripts/analyze.py data/songs                 # chord sheets + capo suggestions
python scripts/recognize.py data/test_audio          # accuracy on the labelled clips
python -m pytest tests -q                            # tests
```

## API

The app is a thin client over a JSON API (interactive docs at <http://127.0.0.1:8000/docs>).

| method | path | |
|---|---|---|
| POST | `/api/songs` | upload (`file`; optional `stems`, `language`, `title`) |
| GET | `/api/songs` | library |
| GET | `/api/songs/{id}` | status: `queued` / `running` / `done` / `error`; `stage`; `refining`; `warnings` |
| GET | `/api/songs/{id}/result` | chords, lyrics, `sheet` (chords placed on words), `display_chords`, capo options |
| GET | `/api/songs/{id}/audio` | the audio (HTTP Range, for seeking) |
| PUT | `/api/songs/{id}/lyrics` | save corrected lines `{"lines": [{"start", "end", "text"}]}` |
| POST | `/api/songs/{id}/lyrics/search` | look lyrics up again `{"title", "artist"}` |
| PUT | `/api/songs/{id}/lyrics/text` | use pasted lyrics `{"text"}` (LRC or plain) |
| POST | `/api/songs/{id}/lyrics/transcribe` | transcribe with Whisper (slow fallback) |
| DELETE | `/api/songs/{id}/lyrics/edits` | go back to Whisper's lyrics |
| PATCH | `/api/songs/{id}` | rename (`title`, `artist`) |
| POST | `/api/songs/{id}/reanalyze` | run again |
| DELETE | `/api/songs/{id}` | remove from the library |

## Online demo (GitHub Pages)

`docs/` holds a static copy of the app: the same page, reading pre-built JSON instead of talking to a server,
with one synthetic demo song (no copyrighted audio or lyrics). Uploading and editing are hidden there.

```bash
python scripts/build_demo.py        # regenerate docs/ after changing the web app
```

On GitHub: **Settings > Pages > Build and deployment > Deploy from a branch > `main` / `/docs`**.
The site appears at `https://<username>.github.io/chordscope/` a minute later.

The full app isn't hosted because it needs ~4 GB of memory for Demucs and Whisper; free hosts don't offer that.

## Limitations

- Major and minor chords only. 7ths, sus and slash chords come out as their closest major/minor chord.
- 4/4 time is assumed for the 4-bar rows in instrumental parts.
- Lyrics need the song to be in LRCLIB (most popular songs are). Word timing comes from forced alignment
  on the separated vocals; it is less precise for languages Whisper knows less well (e.g. Hindi written in
  Latin letters), and lines it can't align keep an estimate spread by word length.
- Lyric lessons: transcribing sung words with Whisper was tried first and dropped as the default. Even on the
  separated vocals it misheard many words, and on a laptop CPU it took 10-15 minutes per song.
- Songs with no singing show a chord chart with no lyrics.
- Single-note tabs (from the original plan) are not included yet.

## Credits

Demucs (Meta, MIT) · LRCLIB lyrics database (lrclib.net) · Whisper (OpenAI, MIT) via faster-whisper (MIT) ·
librosa (ISC) · mir_eval (MIT) · FastAPI (MIT). Lyrics are copyrighted by their owners: the app shows them
on your own computer; don't publish them. Fonts: Literata and Barlow (SIL Open Font License, see `src/chordscope/web/fonts/`).
Audio you add stays on your computer; keep copyrighted songs out of any public repo
(`.gitignore` already excludes audio and the library).

## Licence

MIT, see [`LICENSE`](LICENSE).
