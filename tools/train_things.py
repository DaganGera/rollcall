"""Is it an animal at all? Fits the check that decides it, on what kaggle/whole saw in about 8,800 photos. Put its whole_*.npz files in data/raw/whole.

Fitted on: calibration wildlife (clean and artificially dim), empty frames from the training cameras, and half of the other material. Object categories and photographers
are never on both sides. The test side is scored by tools/evaluate_whole.py with the live system's own code.      python tools/train_things.py [cut]"""
import glob, hashlib, json, sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
R = Path(__file__).parents[1]; sys.path.insert(0, str(R)); from rollcall import things
from rollcall.heads import unit
half = lambda s: int(hashlib.md5(("half" + str(s)).encode()).hexdigest(), 16) % 2


def side(m):
    """'fit' or 'test' for one photo."""
    if m["role"] == "coco": return "fit" if half(m["main"] if m["kind"] == "object" else m["id"]) else "test"
    if m["role"] == "extra": return "fit" if half(m["by"]) else "test"
    if m["role"] == "empty": return "test" if m["split"] == "test" else "fit"
    return "fit" if m["split"] == "cal" else "test"


def load():
    E, M = [], []
    for s, f in enumerate(sorted(glob.glob(str(R / "data/raw/whole/whole_*.npz")))):
        z = np.load(f); m = json.loads(str(z["m"])); E.append(z["e"].astype(np.float32)); [q.update(photo=f"{s}-{q['p']}") for q in m]; M += m
    return unit(np.concatenate(E)), M


def truth(m):
    """1: this region is an animal, 0: it is not, -1: cannot be sure."""
    k, whole = m["kind"], m["how"] == "all"
    if k in ("object", "person", "empty", "plant", "fungus"): return 0
    if k in ("wild", "insect", "spider", "reptile"): return 1 if whole or m["md"] > .2 else -1
    if m["crowd"]: return -1
    if whole: return 1 if max(a["share"] for a in m["animals"]) > .12 else -1
    o = things.iou(m["box"], [a["box"] for a in m["animals"]]).max(); return 1 if o > .5 else 0 if o < .08 else -1


def main():
    from rollcall.predict import brain, image_evidence, likeness, old_presence
    E, M = load(); s = np.array([side(m) for m in M]); y = np.array([truth(m) for m in M]); k = np.where((s == "fit") & (y >= 0))[0]; B = brain("image"); X = []
    for i in np.array_split(k, max(1, len(k) // 1500)): e = image_evidence(E[i], B); md = np.array([M[j]["md"] for j in i]); X.append(things.features(e["emb"], old_presence(e["emb"], md, B), md, [M[j]["wit"] for j in i], likeness(e["emb"], e, B)))
    X = np.concatenate(X); Y = y[k]; kind = np.array([M[j]["kind"] for j in k]); group = np.array([hashlib.md5(str(M[j]["main"] if M[j]["role"] == "coco" else M[j]["by"] or M[j]["id"]).encode()).hexdigest() for j in k]); fold = np.array([int(g, 16) % 5 for g in group])
    print("regions to fit on", len(k), "animals", int(Y.sum()), {a: int((kind == a).sum()) for a in sorted(set(kind))}); w = np.ones(len(k))
    for v in (0, 1):          # every kind of thing has an equal say on its own side
        ks = sorted(set(kind[Y == v])); [w.__setitem__((kind == a) & (Y == v), len(k) / 2 / len(ks) / ((kind == a) & (Y == v)).sum()) for a in ks]
    fit = lambda t, C: LogisticRegression(C=C, max_iter=3000).fit(X[t], Y[t], sample_weight=w[t])
    from sklearn.metrics import log_loss, roc_auc_score
    best = None
    for C in (.02, .1, .5, 2.):
        p = np.zeros(len(k)); [p.__setitem__(fold == f, fit(fold != f, C).predict_proba(X[fold == f])[:, 1]) for f in range(5)]; l = log_loss(Y, p, sample_weight=w); print("C", C, "loss", round(l, 4), "AUC", round(roc_auc_score(Y, p), 4), flush=True); best = min([best, (l, C, p)], key=lambda q: q[0]) if best else (l, C, p)
    _, C, p = best; print("share of regions called animals, by kind and cut:")
    for cut in (.2, .3, .4, .5, .6): print(cut, {a: round(float((p[kind == a] > cut).mean()), 3) for a in sorted(set(kind))})
    print("share of whole photos called animals: any region above the cut, or the whole frame above cut + .25"); ph = np.array([M[j]["photo"] for j in k]); every = np.array([M[j]["how"] == "all" for j in k])
    for cut in (.3, .4, .5, .6, .7): t = pd.DataFrame(dict(ph=ph, kind=kind, y=np.where(every, p > min(.9, cut + .25), p > cut))).groupby("ph").agg(kind=("kind", "first"), y=("y", "max")); print(cut, t.groupby("kind").y.mean().round(3).to_dict(), "photos", len(t))
    m = fit(np.ones(len(k), bool), C); cut = float(sys.argv[1]) if len(sys.argv) > 1 else .4
    # plants: how close a name must be before "a plant" is said. Set so that at most 1 in 50 photos of objects and empty frames would be called one
    a = [j for j, q in enumerate(M) if s[j] == "fit" and q["how"] == "all" and q["kind"] in ("object", "person")]; v = things.kinds(E[a], B)[1] / 20 + .2; pl = [j for j, q in enumerate(M) if s[j] == "fit" and q["how"] == "all" and q["kind"] in ("plant", "fungus")]; vp = things.kinds(E[pl], B)[1] / 20 + .2; pc = float(np.quantile(v, .98)); print("plant cut", round(pc, 3), "plants above it", round(float((vp > pc).mean()), 3))
    np.savez(R / "models/things_fit.npz", w=m.coef_[0].astype(np.float32), b=np.float32(m.intercept_[0]), cut=np.float32(cut), cut_all=np.float32(min(.9, cut + .25)), plant_cut=np.float32(pc)); print("saved with cut", cut)
if __name__ == "__main__": main()
