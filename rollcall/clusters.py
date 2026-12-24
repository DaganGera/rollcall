"""Group unfamiliar observations into recurring patterns, then ask whether each pattern is an animal or an artefact."""
import numpy as np, pandas as pd, hdbscan
from sklearn.decomposition import PCA
from .heads import unit


def group(X, dims=8, smallest=5):
    X = unit(X - X.mean(0)); Y = PCA(min(dims, len(X) - 1), random_state=0).fit_transform(X); return hdbscan.HDBSCAN(min_cluster_size=smallest, min_samples=3).fit(Y).labels_, Y


def split(X, lab, times=2.):
    """Very large groups are regrouped on their own, because fine differences vanish next to the big ones."""
    lab = lab.copy(); c = [c for c in set(lab) if c >= 0]; big = np.median([(lab == c).sum() for c in c]) * times if c else 0
    for g in c:
        i = np.where(lab == g)[0]
        if len(i) > max(big, 40):
            s, _ = group(X[i], smallest=8)
            if s.max() >= 1 and (s >= 0).mean() > .5: lab[i] = np.where(s < 0, -1, np.where(s == 0, g, lab.max() + s))
    return lab


def flat(Y, seed=0):
    from sklearn.manifold import TSNE
    P = TSNE(2, perplexity=min(25, max(3, len(Y) // 5)), init="pca", random_state=seed).fit_transform(Y); P = (P - P.min(0)) / (np.ptp(P, 0) + 1e-9); return P


def audit(labels, who, animal):
    """who: recorder, photographer or camera; animal: probability that an animal is present at all."""
    out = {}
    for c in sorted(set(labels) - {-1}):
        i = labels == c; v = pd.Series(np.asarray(who)[i]).value_counts(); top, n = float(v.iloc[0] / i.sum()), int(len(v)); a = float(np.median(np.asarray(animal)[i]))
        why = "background noise, not an animal" if a < .5 else f"nearly all from one source ({top:.0%}), so it may be the equipment" if top > .8 and i.sum() >= 5 else ""; out[int(c)] = dict(size=int(i.sum()), sources=n, top_source=round(top, 3), animal=round(a, 3), artefact=bool(why), why=why)
    return out
