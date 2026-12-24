"""Recurring patterns in a new batch of files: which unfamiliar observations are probably the same animal, and which files are copies.

clusters.py does this for our own large collection. This is the small-batch version: it needs no minimum number of files and nothing but numpy and scipy."""
import json
from functools import lru_cache
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from .heads import unit
from .sound import MODELS


@lru_cache
def level(): f = MODELS / "patterns.json"; return json.loads(f.read_text()) if f.exists() else dict(photo=.75, sound=.6, copy=.985)


@lru_cache
def middle(kind): z = np.load(MODELS / f"{kind}_brain.npz"); return unit(z["bank"].astype(np.float32)).mean(0)


def alike(X, kind): U = unit(unit(X) - middle("image" if kind == "photo" else "sound")); return U @ U.T


def gather(X, kind, cut=None):
    """Average-link grouping: two sets join while their members are, on average, closer than the cut."""
    if len(X) < 2: return np.zeros(len(X), int)
    D = np.clip(1 - alike(X, kind), 0, 2); i = np.triu_indices(len(X), 1); return fcluster(linkage(D[i], "average"), cut or level()[kind], "distance") - 1


def same(a, b):
    """The same picture, pixel for pixel, give or take a resave. Two frames of one burst look alike to the encoder but differ here."""
    x, y = (np.asarray(q["print"], np.float32) for q in (a, b)); return bool(np.abs((x - x.mean()) / (x.std() + 1e-3) - (y - y.mean()) / (y.std() + 1e-3)).mean() < .04)


def arrange(obs):
    """Raw observations -> (one dict per observation with pattern and duplicate_of, a list of the patterns). Patterns found by sound and by photo join when one observation has both."""
    n = len(obs); out = [dict(pattern=None, duplicate_of=None) for _ in obs]; up = list(range(n)); seen = np.zeros(n, bool)
    def root(i):
        while up[i] != i: i = up[i]
        return i
    for kind, key in (("photo", "image"), ("sound", "sound")):
        have = [i for i, o in enumerate(obs) if (o.get(key) or {}).get("emb") is not None and len(o[key]["emb"])]
        if len(have) < 2: continue
        X = np.stack([unit(unit(obs[i][key]["emb"]).mean(0)) for i in have]); S = unit(X) @ unit(X).T
        for b in range(len(have)):          # a copy of an earlier file: the same picture or recording saved again
            a = int(np.argmax(S[b, :b])) if b else 0
            if b and S[b, a] > (level()["copy"] if kind == "sound" else .9) and (kind == "sound" or same(obs[have[a]][key], obs[have[b]][key])): out[have[b]]["duplicate_of"] = out[have[a]]["duplicate_of"] or obs[have[a]]["name"]
        odd = [k for k, i in enumerate(have) if obs[i]["status"] in ("unfamiliar", "ambiguous") and obs[i][key]["found"]]
        if len(odd) < 2: continue
        lab = gather(X[odd], kind)
        for c in set(lab):
            m = [have[odd[k]] for k in np.where(lab == c)[0]]
            if len(m) > 1: seen[m] = True; [up.__setitem__(root(j), root(m[0])) for j in m[1:]]
    G = {}
    for i in np.where(seen)[0]: G.setdefault(root(int(i)), []).append(int(i))
    pats = []
    for k, m in enumerate(sorted(G.values(), key=lambda m: -len(m)), 1):
        names = [obs[i]["name"] for i in m]; real = [i for i in m if not out[i]["duplicate_of"]]; leads = [(obs[i].get("lead") or {}).get("name") for i in m]; leads = [x for x in leads if x]; best = max(set(leads), key=leads.count) if leads else None
        for i in m: out[i]["pattern"] = k
        pats.append(dict(id=k, files=names, size=len(m), separate_files=len(real), probably=best if best and leads.count(best) * 2 > len(m) else None, priority=int(max(obs[i].get("priority") or 0 for i in m)), note="Only copies of one file, so this is not a repeated sighting" if len(real) < 2 else f"{len(real)} separate files look or sound like the same animal"))
    return out, pats
