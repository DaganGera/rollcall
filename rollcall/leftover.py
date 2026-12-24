"""Leftover listening.

Perch's embedding of a clip is exactly the mean of 64 local embeddings (16 time steps x 4 frequency bands). So a clip can
be taken apart without approximation: assign each cell to background or to a known species, remove what is explained,
and what remains is itself a valid embedding of the unexplained part. If the remainder is animal-like but resembles no
known species, that is a candidate stranger, and its cells say when and where in the recording to listen.
"""
import numpy as np
from scipy.special import softmax
from .heads import unit, adam_linear


def fit_cells(C, label, K, rounds=3, seed=0, max_cells=160000):
    """C: n x 64 x d. label: species index, or K for background clips. Learns cell labels by alternating assignment:
    a clip of a species contains that species in only some cells; the rest belong to the background."""
    n, m, d = C.shape; X = unit(C.reshape(-1, d)) * 6; y = np.repeat(label, m); w = np.ones(len(y), np.float32); r = np.random.default_rng(seed); bgclip = y == K
    cnt = np.bincount(y, minlength=K + 1); w = np.clip(cnt[:K].mean() / np.maximum(cnt, 1), .3, 4)[y] ** .5; y0 = y.copy()
    for k in range(rounds):
        j = r.permutation(len(y))[:max_cells]; W, b = adam_linear(X[j], np.eye(K + 1, dtype=np.float32)[y[j]], w[j], epochs=5, lr=6e-3, batch=2048, l2=1e-4, seed=k)
        P = softmax(X @ W + b, 1); own = P[np.arange(len(y)), y0]; bg = P[:, K]; q = own.reshape(n, m); keep = q >= np.sort(q, 1)[:, [-8]]        # at least the eight best cells stay with the species
        y = np.where(bgclip | ((bg > own) & ~keep.ravel()), K, y0)
    return W, b


def cell_probs(C, W, b): n, m, d = C.shape; return softmax((unit(C.reshape(-1, d)) * 6) @ W + b, 1).reshape(n, m, -1)


def part(C, mask):
    """Embedding of the chosen cells only."""
    s = mask.sum(1, keepdims=True); return unit((C * mask[..., None]).sum(1) / np.maximum(s, 1))


def explain(C, P, heard, bg_cut=.3, own_cut=.5):
    """heard: n x K booleans, the species already recognised. Returns masks of animal cells and of unexplained animal cells."""
    K = P.shape[2] - 1; animal = P[..., K] < bg_cut; mine = (P[..., :K] * heard[:, None, :]).sum(2) / np.maximum(1 - P[..., K], 1e-6); return animal, animal & (mine < own_cut)


def unexplained(P, heard):
    """How much of the clip is animal sound that the recognised species do not account for (0 to 1)."""
    K = P.shape[2] - 1; an = 1 - P[..., K]; mine = (P[..., :K] * heard[:, None, :]).sum(2) / np.maximum(an, 1e-6); return (an * (1 - mine)).mean(1)


def listen(C, S, W, b):
    """Everything leftover listening has to say about clips C, given species probabilities S."""
    Q = cell_probs(C, W, b); heard = S > .5; heard[np.arange(len(S)), S.argmax(1)] = True; an, left = explain(C, Q, heard); return dict(amount=unexplained(Q, heard), animal=an, left=left)
