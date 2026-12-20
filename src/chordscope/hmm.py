"""
Day 3: smoothing chord predictions with a Hidden Markov Model + Viterbi decoding.

The problem with Day 2
----------------------
Template matching decides each 23 ms frame on its own. When two chords score almost the same,
the label flips back and forth ("flicker"), producing many more chord changes than exist.

The HMM view
------------
* Hidden states:  the 25 chords (24 major/minor + "N" for no chord). We can't observe them.
* Observations:   the chroma frames. We can.
* Emission prob:  P(this chroma | chord c). We get it from template similarity: higher cosine
                  similarity -> more likely. (softmax over chords with a "sharpness" beta)
* Transition prob: P(chord at t+1 | chord at t). Chords last a long time, so staying on the same
                  chord is far more likely than changing. One number, p_stay, controls this.

Viterbi = dynamic programming
-----------------------------
Find the single most likely chord SEQUENCE, not the best chord per frame:

    best[t][c] = log P(obs_t | c) + max over prev p of ( best[t-1][p] + log P(c | p) )

Keep a back-pointer to the argmax p for every (t, c), then walk back from the best final state.
Cost: O(T * K^2) for T frames and K states. With K=25 that's ~600 operations per frame: instant.

This is exactly the same algorithm we'll use for choosing frets in week 2 (tabs): there the
states are (string, fret) positions and the "transition cost" is how far the hand moves.
"""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from .features import Features
from .key import Key, estimate_key, key_from_chords
from .labels import NO_CHORD, Segment, frames_to_segments
from .templates import TemplateSet, build_templates, similarity


# --------------------------------------------------------------------------------------
# The algorithm itself, written out so you can see (and explain) every step.
# --------------------------------------------------------------------------------------
def viterbi(log_emit: np.ndarray, log_trans: np.ndarray, log_init: np.ndarray) -> np.ndarray:
    """
    log_emit:  [K, T]  log P(observation at t | state k)
    log_trans: [K, K]  log P(next = j | current = i), rows = from, cols = to
    log_init:  [K]     log P(first state = k)
    returns:   [T]     index of the most likely state at every time step
    """
    K, T = log_emit.shape
    best = np.empty((K, T))             # best[k, t]: score of the best path ending in k at time t
    back = np.empty((K, T), dtype=int)  # back[k, t]: which state that best path came from

    best[:, 0] = log_init + log_emit[:, 0]
    for t in range(1, T):
        # cand[i, j] = score of being in i at t-1 and moving to j.
        cand = best[:, t - 1][:, None] + log_trans
        back[:, t] = cand.argmax(axis=0)
        best[:, t] = cand.max(axis=0) + log_emit[:, t]

    path = np.empty(T, dtype=int)
    path[-1] = best[:, -1].argmax()
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[path[t], t]
    return path


# --------------------------------------------------------------------------------------
# Turning chroma into HMM inputs
# --------------------------------------------------------------------------------------
def transition_matrix(n_states: int, p_stay: float) -> np.ndarray:
    """Stay with probability p_stay, otherwise jump to any other state equally likely."""
    p_move = (1 - p_stay) / (n_states - 1)
    T = np.full((n_states, n_states), p_move)
    np.fill_diagonal(T, p_stay)
    return T


def emission_log_probs(scores: np.ndarray, beta: float, no_chord_score: np.ndarray) -> np.ndarray:
    """
    scores:          [24, T] cosine similarities from Day 2
    no_chord_score:  [T]     pseudo-similarity for "N" (high during silence)
    beta:            sharpness. Large beta -> trusts the best template a lot (less smoothing).
    Returns log-softmax over the 25 states, per frame.
    """
    s = np.vstack([scores, no_chord_score[None, :]]) * beta
    s -= s.max(axis=0, keepdims=True)
    return s - np.log(np.exp(s).sum(axis=0, keepdims=True))


def _no_chord_score(feats: Features, silence_db: float) -> np.ndarray:
    """~1 when the frame is near-silent, ~0 when it's loud."""
    loud_db = 20 * np.log10(feats.rms / (feats.rms.max() + 1e-9) + 1e-9)
    return 1.0 / (1.0 + np.exp((loud_db - silence_db) / 3.0))


# --------------------------------------------------------------------------------------
# Optional: beat-synchronous chroma
# --------------------------------------------------------------------------------------
def beat_sync(feats: Features, chroma: np.ndarray, rms: np.ndarray):
    """
    Chords almost always change on a beat. Averaging chroma over each beat (instead of
    23 ms frames) gives ~20x fewer, much cleaner observations, and every chord boundary
    lands on a beat. Returns (chroma_beats, rms_beats, beat_start_times).
    """
    _, beat_frames = librosa.beat.beat_track(y=feats.y, sr=feats.sr, hop_length=feats.hop)
    n = chroma.shape[1]
    beat_frames = _fill_missing_beats(np.asarray(beat_frames), n)
    bounds = librosa.util.fix_frames(beat_frames, x_min=0, x_max=n)
    c = librosa.util.sync(chroma, bounds, aggregate=np.median)
    r = librosa.util.sync(rms[None, :], bounds, aggregate=np.mean)[0]
    times = feats.times[np.minimum(bounds[:-1], n - 1)]
    return c, r, times


def _fill_missing_beats(beat_frames: np.ndarray, n_frames: int) -> np.ndarray:
    """
    The beat tracker needs a few seconds to lock on, so it usually misses the first and last
    beats. Without a fix, the whole intro becomes ONE observation spanning several chords.
    Extend the beat grid backwards to 0 and forwards to the end at the median beat period.
    """
    if len(beat_frames) < 2:
        return beat_frames
    period = float(np.median(np.diff(beat_frames)))
    before = np.arange(beat_frames[0] - period, 0, -period)[::-1]
    after = np.arange(beat_frames[-1] + period, n_frames, period)
    allb = np.round(np.concatenate([before, beat_frames, after])).astype(int)
    return allb[allb > period / 2]  # no sliver of a beat right at 0 s (0 is added later)


# --------------------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------------------
@dataclass
class HMMRecognition:
    segments: list[Segment]
    labels: list[str]       # per observation (frame or beat)
    times: np.ndarray       # start time of each observation
    log_emit: np.ndarray
    key: Key | None


def recognize_hmm(
    feats: Features,
    templates: TemplateSet | None = None,
    p_stay: float | None = None,
    beta: float | None = None,
    beats: bool = True,
    silence_db: float = -40.0,
    key_penalty: float = 1.0,
    key_method: str = "chords",
) -> HMMRecognition:
    """
    beats:  True (default since Day 4) decodes one chord per beat; False decodes per 23 ms frame.
            Per-beat won on real songs (Day 4); per-frame is slightly better on synthetic clips.
    p_stay: probability of staying on the same chord from one observation to the next.
            Default 0.8 per beat, 0.99 per frame (frames are ~20x shorter than beats).
    beta:   emission sharpness (see emission_log_probs). Default 60 per beat, 20 per frame.
    key_penalty: log-probability penalty for chords outside the estimated key (0 = off).
            It is scaled by beta/20 internally, so 1.0 means the same strength in both modes.
            1.0 is a soft nudge: it settles close calls (Am vs A) but a chord that is clearly
            present still wins, which matters because real songs borrow out-of-key chords.
    key_method: "chords" (default): decode once with no prior, estimate the key from those
            chords, then decode again with the prior. "profile": Krumhansl-Kessler on chroma.
    """
    templates = templates or build_templates()
    if p_stay is None:
        p_stay = 0.8 if beats else 0.99
    if beta is None:
        beta = 60.0 if beats else 20.0
    chroma, rms, times = feats.chroma, feats.rms, feats.times
    if beats:
        chroma, rms, times = beat_sync(feats, chroma, rms)

    scores = similarity(chroma, templates)
    fake = Features(feats.y, feats.sr, feats.hop, chroma, rms, times)
    log_emit = emission_log_probs(scores, beta, _no_chord_score(fake, silence_db))

    K = log_emit.shape[0]
    log_trans = np.log(transition_matrix(K, p_stay))
    log_init = np.full(K, -np.log(K))
    state_labels = templates.labels + [NO_CHORD]

    key = None
    if key_penalty > 0:
        if key_method == "profile":
            key = estimate_key(feats.chroma)
        else:  # first pass without a key prior
            first = [state_labels[i] for i in viterbi(log_emit, log_trans, log_init)]
            key = key_from_chords(frames_to_segments(first, times, feats.duration))
        in_key = key.chords()
        pen = key_penalty * beta / 20.0
        prior = np.array([0.0 if lab in in_key else -pen for lab in templates.labels] + [0.0])
        log_emit = log_emit + prior[:, None]

    path = viterbi(log_emit, log_trans, log_init)
    labels = [state_labels[i] for i in path]
    segments = frames_to_segments(labels, times, feats.duration)
    return HMMRecognition(segments, labels, times, log_emit, key)
