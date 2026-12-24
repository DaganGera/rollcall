"""Naming a call that is not on the list, with two listeners instead of one.

Perch and BirdNET+ were trained by different groups on different recordings, so where they agree on a name it is usually right and where
they differ neither should be trusted alone. Each scores the species that live in these hills (models/local_sounds.npz); a small
model weighs the two scores with how widespread the species is, and gives one probability per name and one for "none of these".
Its seven numbers were fitted on older recordings that no exam uses (tools/tune_second_ear.py). A name Varugai was taught is only doubted
when the second listener is quite sure of another; it is never replaced. BirdNET+ V3.0: Apache 2.0. Without its file, Perch is used alone."""
from functools import lru_cache
import json
import numpy as np
from . import sound as snd
from .sound import session
ROOT = snd.MODELS.parent
FILE, SPAN = "birdnet_v3.onnx", 3 * snd.SR


@lru_cache
def local():
    z = np.load(ROOT / "models/local_sounds.npz"); return {k: z[k] for k in z.files}


@lru_cache
def fit(): return json.loads((ROOT / "models/second_ear.json").read_text())


def cuts():
    """(how sure it must be to say a name, how sure to cast doubt on a species Varugai was taught).
    A name is said when it is likelier than not, as with photos. Overruling needs the stricter, fitted limit."""
    return .5, fit()["both" if (ROOT / "models" / FILE).exists() else "perch alone"]["cut"]


def windows(x, limit=12):
    """Three-second pieces, half overlapping, the liveliest ones if there are many, each at full volume."""
    x = np.pad(x, (0, max(0, SPAN - len(x)))); at = np.arange(0, len(x) - SPAN + 1, SPAN // 2)
    if len(at) > limit: at = np.sort(at[np.argsort(-snd.liveliness(np.pad(x, (0, snd.WIN)), at))[:limit]])
    w = np.stack([x[i:i + SPAN] for i in at]); return (w / (np.abs(w).max(1, keepdims=True) + 1e-6)).astype(np.float32)


def birdnet(x):
    """Best score of every local species over the recording, or None when the model file is absent."""
    if not (ROOT / "models" / FILE).exists(): return None
    s, w = session(FILE), windows(x); return np.concatenate([s.run(["predictions"], {"input": w[i:i + 4]})[0] for i in range(0, len(w), 4)]).max(0)


def table(logits, heard):
    """One row per local species: Perch's score, BirdNET's, how widespread it is, and which of those are unknown."""
    z = local(); P, B = z["perch"], z["birdnet"]; p = np.where(P >= 0, logits.max(0)[P], np.nan); b = np.full(len(P), np.nan) if heard is None else np.where(B >= 0, heard[B], np.nan); g = z["range"]
    lo = np.log(np.clip(b, 1e-5, 1 - 1e-5) / (1 - np.clip(b, 1e-5, 1 - 1e-5)))
    return np.stack([np.nan_to_num(p / 10), np.isnan(p), np.nan_to_num(lo / 10), np.isnan(b), np.log(np.clip(np.nan_to_num(g, nan=.01), .003, 1)) / 10], 1)


def weigh(X, w):
    """Probabilities for every local species, then for none of them."""
    s = np.r_[X @ np.array(w["weights"]), w["none"]]; s = np.exp(s - s.max()); return s / s.sum()


def name(logits, x):
    """[(scientific name, probability)], best first, for one recording."""
    heard = birdnet(x); p = weigh(table(logits, heard), fit()["both" if heard is not None else "perch alone"]); o = np.argsort(-p[:-1])[:5]
    return [(str(local()["names"][i]), float(p[i])) for i in o]
