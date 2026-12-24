"""Small numpy models that sit on frozen embeddings. No deep-learning framework is needed to train or run them."""
import numpy as np
from scipy.special import expit, softmax


def unit(x): x = np.asarray(x, np.float32); return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def adam_linear(X, Y, w=None, multilabel=False, l2=1e-4, epochs=25, lr=3e-3, batch=512, seed=0, mask=None):
    """Linear softmax or sigmoid head. mask (n x k) blanks out label entries that are unknown."""
    r = np.random.default_rng(seed); n, d = X.shape; k = Y.shape[1]; W = np.zeros((d, k), np.float32); b = np.zeros(k, np.float32); m = [np.zeros_like(W), np.zeros_like(W), np.zeros_like(b), np.zeros_like(b)]; w = np.ones(n, np.float32) if w is None else w.astype(np.float32); t = 0
    for ep in range(epochs):
        o = r.permutation(n); a = lr * .5 * (1 + np.cos(np.pi * ep / epochs))
        for i in range(0, n, batch):
            j = o[i:i + batch]; x = X[j]; z = x @ W + b; g = ((expit(z) if multilabel else softmax(z, 1)) - Y[j]) * w[j, None]
            if mask is not None: g = g * mask[j]
            g /= len(j); gW, gb = x.T @ g + l2 * W, g.sum(0); t += 1
            for p, G, u, v in ((W, gW, 0, 1), (b, gb, 2, 3)): m[u] = .9 * m[u] + .1 * G; m[v] = .999 * m[v] + .001 * G * G; p -= a * (m[u] / (1 - .9 ** t)) / (np.sqrt(m[v] / (1 - .999 ** t)) + 1e-8)
    return W, b


def ridge_map(X, Y, lam):
    """Closed-form linear map; used as the self-supervised denoiser (degraded embedding -> its clean twin)."""
    A = X.T @ X; return np.linalg.solve(A + lam * np.trace(A) / len(A) * np.eye(len(A)), X.T @ Y).astype(np.float32)


def knn_novelty(x, bank, k=5):
    out = [];
    for i in range(0, len(x), 1024): s = x[i:i + 1024] @ bank.T; out.append(1 - np.sort(np.partition(s, -k, 1)[:, -k:], 1).mean(1))
    return np.concatenate(out)


def fit_temperature(z, y, multilabel=False):
    best = min(np.geomspace(.2, 6, 60), key=lambda T: -np.log(np.clip((expit(z / T) if multilabel else softmax(z / T, 1))[np.arange(len(y)), y], 1e-9, 1)).mean()); return float(best)


def conformal_p(score, calib):
    """How often a genuine known species looks at least this strange. Valid when calibration clips are exchangeable with new ones."""
    c = np.sort(calib); return (len(c) - np.searchsorted(c, score, "left") + 1) / (len(c) + 1)


def benjamini_hochberg(p, rate=.1):
    p = np.asarray(p); o = np.argsort(p); ok = p[o] <= rate * np.arange(1, len(p) + 1) / len(p); out = np.zeros(len(p), bool)
    if ok.any(): out[o[:np.where(ok)[0].max() + 1]] = True
    return out
