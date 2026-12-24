"""Teach a new species from one or a few examples, without retraining and without a network.

The examples are remembered as embeddings. A later observation gets the taught name if it is closer to them than the known species can explain."""
import json, re, threading
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
import numpy as np
from .heads import unit
ROOT = Path(__file__).parents[1]; STORE = ROOT / "data/taught.npz"; _lock = threading.Lock()
VISITOR = ContextVar("visitor", default="")   # set on the public site, so one visitor's names never reach another


def store(): return STORE.with_name(f"taught_{VISITOR.get()}.npz") if VISITOR.get() else STORE


def features(Q, E, bank):
    """Closeness to the examples, to their average, and to the nearest known example."""
    s = Q @ E.T; k = Q @ bank.T; near = -np.sort(-k, 1)[:, :3].mean(1); c = Q @ unit(E.mean(0)); return np.stack([s.max(1), c, near, s.max(1) - near, np.full(len(Q), np.log(len(E)))], 1)


@lru_cache(1)
def rule(): return dict(np.load(ROOT / "models/teach.npz"))


def load():
    p = store()
    if not p.exists(): return {}
    z = np.load(p, allow_pickle=False); out = {}
    for n, k, d, e in zip(z["name"], z["kind"], z["dim"], z["emb"]): out.setdefault(str(n), {}).setdefault(str(k), []).append(e[:d])
    return out


def save(T):
    r = [(n, k, len(e), np.pad(e, (0, 1536 - len(e)))) for n, v in T.items() for k, es in v.items() for e in es]; p = store(); p.parent.mkdir(exist_ok=True)
    if not r: p.unlink(missing_ok=True); return
    a, b, c, d = zip(*r); np.savez(p, name=np.array(a), kind=np.array(b), dim=np.array(c), emb=np.array(d, np.float32))


def teach(name, kind, emb):
    name = re.sub(r"[^\w \-'().]", "", str(name)).strip()[:60]
    if not name: raise ValueError("The new species needs a name")
    with _lock: T = load(); T.setdefault(name, {}).setdefault(kind, []).extend(unit(np.atleast_2d(emb)).astype(np.float32)); save(T)
    return name


def forget(name=None):
    with _lock: T = load(); T = {k: v for k, v in T.items() if name and k != name}; save(T)


def recall(kind, U, bank, T=None):
    """Probability that each observation is each taught species."""
    T = load() if T is None else T; r = rule(); key = "image" if kind == "photo" else kind; out = {}
    for n, v in T.items():
        if v.get(kind): out[n] = 1 / (1 + np.exp(-(features(U, np.stack(v[kind]), bank) @ r[f"{key}_w"] + r[f"{key}_b"])))
    return out
