"""What everyday things are in a photo: a small general detector (D-FINE, 365 kinds of thing). It names bottles, toys and people, and finds every animal in a group.
It is a witness, not the judge: it has never met most Nilgiri species and will call a dark thrush a bottle."""
import json
from functools import lru_cache
import numpy as np
from PIL import Image
from .heads import unit
from .sound import session, MODELS


@lru_cache
def labels(): d = json.loads((MODELS / "things.json").read_text()); a = np.array([l in d["animals"] for l in d["labels"]]); return d["labels"], a


def iou(a, B):
    a, B = np.array(a[:4], float), np.array([b[:4] for b in B], float).reshape(-1, 4); x0, y0, x1, y1 = np.maximum(a[0], B[:, 0]), np.maximum(a[1], B[:, 1]), np.minimum(a[2], B[:, 2]), np.minimum(a[3], B[:, 3]); I = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None); ar = lambda q: (q[..., 2] - q[..., 0]) * (q[..., 3] - q[..., 1]); return I / (ar(a) + ar(B) - I + 1e-6)


def spot(im, floor=.08):
    """Every thing in the photo as (x0, y0, x1, y1, score, name, is it an animal), best first, one name per box."""
    W, H = im.size; L, A = labels(); s = session("things_dfine_s.onnx"); lo, b = s.run(None, {"pixel_values": (np.asarray(im.resize((640, 640), Image.BILINEAR), np.float32) / 255).transpose(2, 0, 1)[None]}); p = 1 / (1 + np.exp(-lo[0])); p[:, 0] = 0; k = p.argmax(1); c = p.max(1); o = [i for i in np.argsort(-c) if c[i] > floor][:60]; out = []
    for i in o:
        cx, cy, w, h = b[0][i]; q = (max(0., (cx - w / 2) * W), max(0., (cy - h / 2) * H), min(W, (cx + w / 2) * W), min(H, (cy + h / 2) * H))
        if not out or iou(q, [x[:4] for x in out]).max() < .7: out.append((*map(float, q), float(c[i]), L[k[i]], bool(A[k[i]])))
    return out


LEAFY = {"flower", "tree", "vase", "leaf", "grass", "vegetable", "cabbage", "potted plant"}


@lru_cache
def other_life():
    """Names of insects, spiders, plants and fungi recorded in India (tools/encode_extra.py), as the photo encoder reads them."""
    z = np.load(MODELS / "other_life.npz"); return dict(names=z["names"].astype(str), common=z["common"].astype(str), group=z["group"].astype(str), emb=unit(z["emb"].astype(np.float32)))


@lru_cache
def _split(): o = other_life(); a = np.isin(o["group"], ["insect", "spider"]); return a, ~a


def kinds(U, B):
    """How close a view comes to the nearest animal name, and to the nearest plant or fungus name."""
    o = other_life(); a, p = _split(); return ((np.maximum((U @ B["all_names"].astype(np.float32).T).max(1), (U @ o["emb"][a].T).max(1)) - .2) * 20, ((U @ o["emb"][p].T).max(1) - .2) * 20)


def nearest(u, B):
    """The best animal name for one view, vertebrate or not: (scientific name, how clearly it wins, kind of animal)."""
    o = other_life(); a, _ = _split(); s = np.r_[u @ B["all_names"].astype(np.float32).T, u @ o["emb"][a].T]; i = int(s.argmax()); q = np.exp((s - s.max()) * 100); return str(np.r_[B["all_labels"].astype(str), o["names"][a]][i]), round(float(1 / q.sum()), 3), str(np.r_[B["all_groups"].astype(str), o["group"][a]][i])


def ranked(u, B, k=5):
    """The k best vertebrate names for one view, best first."""
    s = u @ B["all_names"].astype(np.float32).T; return [str(n) for n in B["all_labels"][np.argsort(-s)[:k]]]


def growing(u, B):
    """Is a photo without an animal a plant or a fungus? (kind, scientific name, how clearly that name wins), or (None, None, 0)."""
    o = other_life(); _, p = _split(); s = o["emb"][p] @ u; an, pl = (float(v[0]) / 20 + .2 for v in kinds(u[None], B)); i = int(s.argmax())
    if pl < float(fit().get("plant_cut", .26)) or pl < an: return None, None, 0.
    q = np.exp((s - s.max()) * 100); return str(o["group"][p][i]), str(o["names"][p][i]), float(1 / q.sum())


SURE = .6      # no outline in 110 photos of objects and people reached this as a known species, and 2% of those in empty frames did (tools/train_things.py)
TAME = {"dog", "cat", "horse", "sheep", "goat", "cow", "chicken", "duck", "goose", "pig", "donkey", "camel", "zebra", "giraffe", "penguin", "polar bear", "panda", "rabbit", "seal", "goldfish", "fish", "lobster", "crab"}     # animals no Nilgiri species is mistaken for often; only used once the check has said "unfamiliar"


SURFACE = {"desk", "table", "dinning table", "dining table", "carpet", "bench", "bed", "couch", "cabinet", "shelf"}


def inside(a, b):
    """The share of the smaller box that lies in the other one."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1]); return max(0, w) * max(0, h) / (min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])) + 1e-6)


def regions(md, th):
    """Where an animal may be: the wildlife detector's boxes, plus any the general detector adds. Each is (x0, y0, x1, y1, wildlife score, weight)."""
    out = [(*b[:4], b[4], b[4]) for b in md]
    for t in [t for t in th if t[6] and t[4] > .2][:14]:
        if not out or iou(t, out).max() < .5: out.append((*t[:4], 0., t[4] * .5))
    return out


def witness(box, th):
    """What the general detector says about one region (None: the whole photo): its best animal, best object and best person there."""
    if not th: return 0., 0., 0.
    near = np.ones(len(th), bool) if box is None else iou(box, th) > .45; a = np.array([t[6] for t in th]); s = np.array([t[4] for t in th]); man = np.array([t[5] == "Person" for t in th]); return tuple(float((s * k).max()) for k in (near & a, near & ~a & ~man, near & man))


@lru_cache
def fit(): z = np.load(MODELS / "things_fit.npz"); return {k: z[k] for k in z.files}


def features(emb, old, md, wit, sure):
    """The clues, in the order the check was fitted on. Shared by tools/train_things.py and the live system."""
    lg = lambda p: np.log(np.clip(p, .005, .995) / (1 - np.clip(p, .005, .995))); return np.hstack([emb * 10, np.asarray(old)[:, None] * .5, lg(np.asarray(md, float))[:, None] * .5, lg(np.asarray(wit, float).reshape(-1, 3)) * .7, np.asarray(sure, float).reshape(len(emb), -1)])


def animal(emb, old, md, wit, sure): F = fit(); return 1 / (1 + np.exp(-(features(emb, old, md, wit, sure) @ F["w"] + F["b"])))


def scenery(th):
    """The clearest thing in the photo that is not an animal, in plain words, or None."""
    t = [t for t in th if not t[6] and t[4] > .5]
    if not t: return None
    big = max(t, key=lambda t: t[4] * ((t[2] - t[0]) * (t[3] - t[1])) ** .05 * (.6 if t[5].split("/")[0].strip().lower() in SURFACE else 1)); return "person" if big[5] == "Person" else big[5].split("/")[0].strip().lower()
