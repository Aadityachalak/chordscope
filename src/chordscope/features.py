"""
Audio -> chroma features.

A chroma vector is 12 numbers per time frame: how much energy is in each pitch class
(C, C#, ..., B), summed over all octaves. Chord recognition works on these vectors.
"""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

SR = 22050
HOP = 512  # 512 / 22050 = 23 ms per frame


@dataclass
class Features:
    y: np.ndarray            # audio samples
    sr: int
    hop: int
    chroma: np.ndarray       # [12, frames], each column max-normalised to 1
    rms: np.ndarray          # [frames] loudness per frame, used to detect silence
    times: np.ndarray        # [frames] start time of each frame in seconds

    @property
    def duration(self) -> float:
        return len(self.y) / self.sr


def load_audio(path, sr: int = SR) -> tuple[np.ndarray, int]:
    y, sr = librosa.load(path, sr=sr, mono=True)
    return y, sr


def compute_features(y: np.ndarray, sr: int = SR, hop: int = HOP) -> Features:
    # Real recordings are rarely tuned exactly to A=440. Estimating the offset and passing it
    # to the CQT keeps each note in the right chroma bin instead of smearing across two.
    tuning = librosa.estimate_tuning(y=y, sr=sr)

    # Harmonic/percussive separation: drums and strum attacks are broadband noise that
    # lights up every chroma bin. Keeping only the harmonic part gives cleaner chroma.
    y_harm = librosa.effects.harmonic(y)

    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=hop, tuning=tuning)
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]

    n = min(chroma.shape[1], len(rms))
    chroma, rms = chroma[:, :n], rms[:n]
    times = librosa.frames_to_time(np.arange(n), sr=sr, hop_length=hop)
    return Features(y=y, sr=sr, hop=hop, chroma=chroma, rms=rms, times=times)


def features_from_file(path) -> Features:
    y, sr = load_audio(path)
    return compute_features(y, sr)
