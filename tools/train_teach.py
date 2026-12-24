"""Teaching from a few examples. How close must a newcomer be to its examples before it gets the taught name?
The rule is fitted on known species that are hidden and then taught back (calibration recordists only), and scored on the real strangers."""
import sys, json, warnings; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1])); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from rollcall.heads import unit
from rollcall.predict import brain, KNOWN
from rollcall.species import STRANGERS
from rollcall.teach import features
ROOT = Path(__file__).parents[1]; RAW = ROOT / "data/raw"; OUT, REP = {}, {}
def data(kind):
    z = np.load(RAW / f"{kind}_emb.npz"); M = pd.read_csv(RAW / f"{kind}_manifest.csv"); k = z["kind"] == "clean"
    if "again" in z.files: k &= z["again"] == 0
    r = z["idx"][k] if kind == "image" else z["win_rec"][z["i"][k]]; U = unit(z["emb"][k].astype(np.float32)); keep = np.unique(r, return_index=True)[1]      # one window per recording
    return U[keep], M.code.to_numpy()[r[keep]].astype(str), M.split.to_numpy()[r[keep]], M.by.astype(str).to_numpy()[r[keep]]
for kind in ("sound", "image"):
    U, code, split, by = data(kind); rng = np.random.default_rng(0); B = unit(brain(kind)["bank"].astype(np.float32)); tr = (split == "train") & np.isin(code, KNOWN); BU, BC = U[tr], code[tr]
    def shots(c, n, pool):
        i = rng.permutation(np.where((code == c) & pool)[0]); return i[:n]
    X, y = [], []
    sp = [c for c in KNOWN if ((code == c) & (split == "cal")).sum() >= 8 and (BC == c).sum() >= 5]
    for c in sp:
        for n in (1, 3, 5):
            for _ in range(3):
                e = shots(c, n, split == "train"); keep = BC != c; q = np.where(split == "cal")[0]; q = q[np.isin(code[q], KNOWN)]; q = np.r_[q[code[q] == c], rng.choice(q[code[q] != c], 60)]; X.append(features(U[q], U[e], BU[keep])); y.append(code[q] == c)
    X, y = np.concatenate(X), np.concatenate(y); m = LogisticRegression(C=1., class_weight=None, max_iter=2000).fit(X, y, sample_weight=np.where(y, (~y).sum() / y.sum() / 3, 1.)); OUT[f"{kind}_w"], OUT[f"{kind}_b"] = m.coef_[0], m.intercept_[0]; p = lambda q, e: 1 / (1 + np.exp(-(features(U[q], U[e], BU) @ m.coef_[0] + m.intercept_[0])))
    for n in (1, 3, 5):
        hit, fk, fo = [], [], []
        for c in STRANGERS:
            t = np.where(code == c)[0]
            if len(t) < n + 5: continue
            for _ in range(5):
                e = shots(c, n, np.ones(len(code), bool)); q = np.array([i for i in t if by[i] not in set(by[e])]); 
                if len(q) < 3: continue
                hit.append((p(q, e) > .5).mean()); k = np.where((split == "test") & np.isin(code, KNOWN))[0]; fk.append((p(k, e) > .5).mean()); o = np.where(np.isin(code, STRANGERS) & (code != c))[0]; fo.append((p(o, e) > .5).mean())
        REP[f"{kind}, {n} example{'s' * (n > 1)}"] = dict(recognised_afterwards=round(float(np.mean(hit)), 3), known_species_wrongly_given_the_name=round(float(np.mean(fk)), 4), other_strangers_wrongly_given_the_name=round(float(np.mean(fo)), 4)); print(kind, n, REP[f"{kind}, {n} example{'s' * (n > 1)}"], flush=True)
np.savez(ROOT / "models/teach.npz", **OUT); (ROOT / "outputs/eval_teach.json").write_text(json.dumps(REP, indent=1))
