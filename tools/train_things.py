"""Step 2: is it an animal at all? Fits the check on everyday photos plus the wildlife photos, and tests it on kinds of thing it was not fitted on.

    python tools/see_things.py && python tools/train_things.py"""
import glob, json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
R = Path(__file__).parents[1]; sys.path.insert(0, str(R)); from rollcall import things; from rollcall.predict import brain, image_evidence, likeness, outcome, cuts, K
E, M = [], []
for f in sorted(glob.glob(str(R / "data/raw/coco/seen*.npz"))): z = np.load(f, allow_pickle=True); E.append(z["e"]); M += json.loads(str(z["m"]))
E = np.concatenate(E); B = brain("image"); lg = lambda p: np.log(np.clip(p, .005, .995) / (1 - np.clip(p, .005, .995)))
def seen(m):
    """What the general detector says about one region: its best animal and its best thing there."""
    T = m["things"]
    if not T: return 0., 0., 0., 0.
    o = things.iou(m["box"], T) if m["how"] != "all" else np.ones(len(T)); a = np.array([t[6] for t in T]); s = np.array([t[4] for t in T]); near = o > .45; pick = lambda k: float((s * k).max()) if k.any() else 0.; person = np.array([t[5] == "Person" for t in T]); return pick(near & a), pick(near & ~a & ~person), pick(near & person), pick(a)
G = np.array([seen(m) for m in M]); md = np.array([m["md"] for m in M]); old = E @ B["pW"] * 10 + lg(md) * B["pd"] + B["pb"]
y = np.full(len(M), -1)
for i, m in enumerate(M):          # what is true of each region
    if m["kind"] == "wild": y[i] = 1 if m["how"] in ("md", "all") else -1
    elif m["kind"] in ("object", "person", "empty"): y[i] = 0
    elif not m["crowd"]:
        if m["how"] == "all": y[i] = 1 if max(a["share"] for a in m["animals"]) > .12 else -1
        else: o = things.iou(m["box"], [a["box"] for a in m["animals"]]).max(); y[i] = 1 if o > .5 else 0 if o < .08 else -1
ids = np.array([str(m["id"]) for m in M]); grp = np.array([m["group"] for m in M]); u = y >= 0; kinds = sorted(set(grp) - {"wild", "animal"}); print("regions", len(M), "animal", (y == 1).sum(), "not", (y == 0).sum())
rng = np.random.default_rng(1); half = {i: rng.random() for i in sorted(set(ids))}; hv = np.array([half[i] for i in ids]); fold = np.where(np.isin(grp, ["wild", "animal"]), (hv * 5).astype(int), np.array([kinds.index(g) % 5 if g in kinds else 0 for g in grp]))   # whole kinds of object are held out together
Xall = things.features(E, old, md, G[:, :3], likeness(E, image_evidence(E.copy(), B), B))
def fit(t, C=.02): n = np.bincount(y[t]); return LogisticRegression(C=C, max_iter=4000).fit(Xall[t], y[t], sample_weight=(1 / n)[y[t]] * len(t) / 2)
p = np.zeros(len(M))
for k in range(5): tr = np.where(u & (fold != k))[0]; m = fit(tr); q = fold == k; p[q] = m.predict_proba(Xall[q])[:, 1]
before = 1 / (1 + np.exp(-old)); ev = image_evidence(E.copy(), B); top = np.array([outcome(a, s, cuts()["sharp_photo"])[:K].max() for a, s in zip(ev["species"], ev["strange"])]); p = np.where(top > things.SURE, np.maximum(p, top), p)
kind = np.array([m["kind"] for m in M]); print("regions surer than", things.SURE, "of a known species:", {k: f"{(top[kind == k] > things.SURE).mean():.1%} of {(kind == k).sum()}" for k in sorted(set(kind))})
def photo(score, cut, alone=False):       # one verdict per photo, exactly as the live system does it
    out = {}
    for i in sorted(set(ids)):
        r = np.where(ids == i)[0]; how = [M[j]["how"] for j in r]; box = [j for j, h in zip(r, how) if h in (("md",) if alone else ("md", "th"))]; use = box or [j for j, h in zip(r, how) if h == "all"]; ok = [j for j in use if score[j] > cut]; out[i] = (M[r[0]]["kind"], M[r[0]]["main"], len(ok), len(M[r[0]]["animals"]), M[r[0]]["crowd"], grp[r[0]])
        if not ok and box and not alone: j = [j for j, h in zip(r, how) if h == "all"][0]; out[i] = out[i][:2] + (int(score[j] > cut + .25),) + out[i][3:]
    return out
def report(o): kinds_ = lambda f: [v for v in o.values() if f(v)]; r = lambda L: f"{np.mean([v[2] > 0 for v in L]):.1%} of {len(L)}"; return {"everyday objects called an animal": r(kinds_(lambda v: v[0] == "object")), "bottles called an animal": r(kinds_(lambda v: v[1] == "bottle")), "people called an animal": r(kinds_(lambda v: v[0] == "person")), "empty frames called an animal": r(kinds_(lambda v: v[0] == "empty")), "wildlife photos where the animal is found": r(kinds_(lambda v: v[0] == "wild")), "other animal photos where the animal is found": r(kinds_(lambda v: v[0] == "animal"))}
if __name__ == "__main__":
    a = report(photo(before, 0.6769, True)); print("BEFORE", json.dumps(a, indent=1))
    for cut in (.3, .4, .5, .6, .7): print(cut, report(photo(p, cut)))
    cut = float(sys.argv[1]) if len(sys.argv) > 1 else .5; m = fit(np.where(u)[0]); np.savez(R / "models/things_fit.npz", w=m.coef_[0].astype(np.float32), b=np.float32(m.intercept_[0]), cut=np.float32(cut), cut_all=np.float32(cut + .25))
    (R / "outputs/not_an_animal.json").write_text(json.dumps(dict(note="Five-fold test. Whole kinds of object, and whole photos, were kept out of the fit they were tested on.", before=a, after=report(photo(p, cut)), cut=cut), indent=1)); print("saved with cut", cut)
