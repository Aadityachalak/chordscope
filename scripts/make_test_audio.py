"""
Generate guitar-like test clips with KNOWN chord labels.

Why: real songs have no ground truth. These clips do, so every later step
(chroma, template matching, HMM smoothing) can be scored exactly.

How: Karplus-Strong string synthesis. A burst of noise goes into a delay line
whose length = sample_rate / frequency; averaging adjacent samples on each pass
acts as a low-pass filter, so the sound decays like a plucked string.

Clips named hard_* add a bass line, drums, noise and a 30-cent detune.

Output (in data/test_audio/):
  <name>.wav  - the audio
  <name>.lab  - "start end chord" per line, the standard MIREX chord-label format

Usage:
  python scripts/make_test_audio.py
"""

from pathlib import Path

import numpy as np
import soundfile as sf

SR = 22050
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "test_audio"

# Standard tuning, low E to high E, as MIDI note numbers.
OPEN_STRINGS = [40, 45, 50, 55, 59, 64]

# Open chord shapes: fret per string (low E -> high E), None = string not played.
SHAPES = {
    "C:maj": [None, 3, 2, 0, 1, 0],
    "G:maj": [3, 2, 0, 0, 0, 3],
    "A:min": [None, 0, 2, 2, 1, 0],
    "F:maj": [1, 3, 3, 2, 1, 1],    # barre
    "D:maj": [None, None, 0, 2, 3, 2],
    "E:min": [0, 2, 2, 0, 0, 0],
    "E:maj": [0, 2, 2, 1, 0, 0],
    "A:maj": [None, 0, 2, 2, 2, 0],
}

# Each progression: list of (chord, beats). Played at the given tempo.
PROGRESSIONS = {
    "pop_C_G_Am_F": ([("C:maj", 4), ("G:maj", 4), ("A:min", 4), ("F:maj", 4)] * 2, 100),
    "folk_G_D_Em_C": ([("G:maj", 4), ("D:maj", 4), ("E:min", 4), ("C:maj", 4)] * 2, 90),
    "rock_E_A_D_A": ([("E:maj", 2), ("A:maj", 2), ("D:maj", 2), ("A:maj", 2)] * 3, 120),
}


def midi_to_hz(m: float) -> float:
    """A4 = MIDI 69 = 440 Hz; each semitone multiplies frequency by 2^(1/12)."""
    return 440.0 * 2 ** ((m - 69) / 12)


def pluck(freq: float, duration: float, rng: np.random.Generator, decay: float = 0.996) -> np.ndarray:
    """Karplus-Strong plucked string."""
    n = int(SR * duration)
    period = int(round(SR / freq))
    buf = rng.uniform(-1, 1, period)
    out = np.empty(n)
    for i in range(n):
        out[i] = buf[i % period]
        # average with the next sample -> low-pass -> natural decay
        buf[i % period] = decay * 0.5 * (buf[i % period] + buf[(i + 1) % period])
    return out


def strum(chord: str, duration: float, rng: np.random.Generator, down: bool = True) -> np.ndarray:
    """Pluck every played string, offset by a few ms like a real strum."""
    n = int(SR * duration)
    out = np.zeros(n)
    strings = list(enumerate(SHAPES[chord]))
    if not down:
        strings = strings[::-1]
    for k, (s, fret) in enumerate([x for x in strings if x[1] is not None]):
        offset = int(SR * 0.012 * k)  # 12 ms between strings
        note = pluck(midi_to_hz(OPEN_STRINGS[s] + fret), duration, rng)
        out[offset:] += note[: n - offset]
    return out


def render(progression, bpm: int, rng: np.random.Generator):
    beat = 60.0 / bpm
    audio, labels, t = [], [], 0.0
    for chord, beats in progression:
        seg = np.zeros(int(SR * beat * beats))
        # strum pattern: down on every beat, up on the off-beat
        for b in range(beats * 2):
            start = int(SR * b * beat / 2)
            hit = strum(chord, beat * beats - b * beat / 2, rng, down=(b % 2 == 0))
            hit *= 1.0 if b % 2 == 0 else 0.5
            seg[start:start + len(hit)] += hit[: len(seg) - start]
        audio.append(seg)
        labels.append((t, t + beat * beats, chord))
        t += beat * beats
    y = np.concatenate(audio)
    y /= np.max(np.abs(y)) + 1e-9
    return 0.8 * y, labels


# Harder clips: closer to a real band recording, so later improvements are measurable.
# Each adds a bass line (chord root, low octave), a kick/hat drum pattern, background
# noise, and tunes the whole band 30 cents sharp (real recordings are rarely exactly A=440).
HARD_PROGRESSIONS = {
    "hard_ballad_Am_F_C_G": ([("A:min", 4), ("F:maj", 4), ("C:maj", 4), ("G:maj", 4)] * 2, 76),
    "hard_fast_changes": ([("C:maj", 2), ("A:min", 2), ("E:min", 2), ("G:maj", 2),
                           ("D:maj", 1), ("G:maj", 1), ("C:maj", 2)] * 2, 132),
    # D major is NOT in the key of C. Guards against the key prior (Day 3) erasing borrowed chords.
    "hard_borrowed_C_D_F_C": ([("C:maj", 4), ("D:maj", 4), ("F:maj", 4), ("C:maj", 4),
                               ("G:maj", 4), ("C:maj", 4)], 100),
}
DETUNE_CENTS = 30


def drums(n_samples: int, bpm: int, rng: np.random.Generator) -> np.ndarray:
    out = np.zeros(n_samples)
    beat = int(SR * 60 / bpm)
    t = np.arange(int(SR * 0.15)) / SR
    kick = np.sin(2 * np.pi * (50 + 80 * np.exp(-t * 40)) * t) * np.exp(-t * 18)
    hat = rng.normal(0, 1, int(SR * 0.04)) * np.exp(-np.arange(int(SR * 0.04)) / (SR * 0.008))
    for b in range(0, n_samples, beat):
        out[b:b + len(kick)] += kick[: n_samples - b]
        h = b + beat // 2
        if h < n_samples:
            out[h:h + len(hat)] += 0.3 * hat[: n_samples - h]
    return out


def render_hard(progression, bpm: int, rng: np.random.Generator):
    global OPEN_STRINGS
    saved = OPEN_STRINGS
    OPEN_STRINGS = [m + DETUNE_CENTS / 100 for m in saved]
    try:
        y, labels = render(progression, bpm, rng)
    finally:
        OPEN_STRINGS = saved
    beat = 60.0 / bpm
    bass = np.zeros_like(y)
    pcs = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    for start, end, chord in labels:
        midi = 36 + pcs.index(chord.split(":")[0]) + DETUNE_CENTS / 100  # C2..B2
        if midi > 43.5:
            midi -= 12
        for b in np.arange(start, end - 1e-6, beat):
            i = int(SR * b)
            note = pluck(midi_to_hz(midi), beat, rng, decay=0.998)
            bass[i:i + len(note)] += note[: len(bass) - i]
    mix = y + 0.6 * bass / (np.abs(bass).max() + 1e-9) + 0.35 * drums(len(y), bpm, rng)
    mix += rng.normal(0, 0.02, len(mix))
    mix /= np.abs(mix).max()
    return 0.8 * mix, labels


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for name, (prog, bpm) in PROGRESSIONS.items():
        y, labels = render(prog, bpm, rng)
        sf.write(OUT_DIR / f"{name}.wav", y, SR)
        with open(OUT_DIR / f"{name}.lab", "w") as f:
            for start, end, chord in labels:
                f.write(f"{start:.3f}\t{end:.3f}\t{chord}\n")
        print(f"wrote {name}.wav ({len(y) / SR:.1f}s) + .lab")
    for name, (prog, bpm) in HARD_PROGRESSIONS.items():
        y, labels = render_hard(prog, bpm, rng)
        sf.write(OUT_DIR / f"{name}.wav", y, SR)
        with open(OUT_DIR / f"{name}.lab", "w") as f:
            for start, end, chord in labels:
                f.write(f"{start:.3f}\t{end:.3f}\t{chord}\n")
        print(f"wrote {name}.wav ({len(y) / SR:.1f}s) + .lab")


if __name__ == "__main__":
    main()
