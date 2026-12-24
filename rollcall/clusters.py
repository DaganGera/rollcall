"""Group unfamiliar observations into recurring patterns, then ask whether each pattern is an animal or an artefact."""
import numpy as np, pandas as pd, hdbscan
from sklearn.decomposition import PCA
from .heads import unit


def group(X, dims=8):
    """A group needs at least 5 members, or one in sixty when there are many. Chosen on known species, never on the hidden ones."""
    smallest = max(5, len(X) // 60)
    X = unit(X - X.mean(0)); Y = PCA(min(dims, len(X) - 1), random_state=0).fit_transform(X); return hdbscan.HDBSCAN(min_cluster_size=smallest, min_samples=3).fit(Y).labels_, Y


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
