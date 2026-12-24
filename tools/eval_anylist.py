"""How well can it answer from a label list it was never trained on? Text and the sound model's own classes only, no trained heads.

Sharpness and the "not on this list" cut-off are set on calibration photographers and recordists with known species; the test uses other people's files, and species we never taught."""
import json, sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from rollcall.anylist import Labels, names, resolve
from rollcall.heads import unit
from rollcall.predict import KNOWN
from rollcall.species import INFO, STRANGERS
ROOT = Path(__file__).parents[1]; RAW = ROOT / "data/raw"; CODES = list(INFO); L = Labels([INFO[c]["common"] for c in CODES]); print("not understood:", [l for l, k in zip(L.labels, L.kind) if k != "species"]); out, R = {}, {}
z = np.load(RAW / "image_emb.npz"); M = pd.read_csv(RAW / "image_manifest.csv"); k = np.isin(z["kind"], ["clean", "night"]) & np.isin(M.code.to_numpy().astype(str)[z["idx"]], CODES)
if "again" in z.files: k &= z["again"] == 0
U = unit(z["emb"][k].astype(np.float32)); r = z["idx"][k]; kind = z["kind"][k]; code = M.code.to_numpy().astype(str)[r]; split = M.split.to_numpy()[r]; y = np.array([CODES.index(c) for c in code]); strange = np.isin(code, STRANGERS); Z = L.photo(U)
fit = lambda Z, y: float(minimize_scalar(lambda a: -log_softmax(Z * a, 1)[np.arange(len(y)), y].mean(), bounds=(.02, 5), method="bounded").x)
cal = (split == "cal") & ~strange & (kind == "clean"); out["photo_scale"] = round(fit(Z[cal], y[cal]), 3); top = Z.argmax(1) == y; bal = lambda k: float(pd.Series(top[k]).groupby(code[k]).mean().mean()); test = split != "train"; test &= split != "cal"
for n in ("clean", "night"): R[f"photo, {n}, 48 labels"] = dict(known=round(bal((kind == n) & test & ~strange), 3), never_taught=round(bal((kind == n) & strange), 3))
# photos of species that are not on the list
E = names()[2]; rows = np.array([L.rows[CODES.index(c)][0] for c in CODES]); S = U @ E.T; rng = np.random.default_rng(0)
def gap(listed): s = S.copy(); i = [CODES.index(c) for c in listed]; s[:, rows[i]] = -9; return s.max(1) - np.stack([(U @ L.text[j].T).max(1) for j in i], 1).max(1)
X, Y = [], []
for _ in range(8): h = set(rng.choice(KNOWN, len(KNOWN) // 2, replace=False)); X.append(gap(sorted(h))[cal]); Y.append(~np.isin(code[cal], list(h)))
X, Y = np.concatenate(X), np.concatenate(Y); m = LogisticRegression(C=1e4, class_weight="balanced").fit(X[:, None] * 10, Y); out["out_scale"] = round(float(m.coef_[0, 0] * 10), 2); out["out_cut"] = round(float(-m.intercept_[0] / m.coef_[0, 0] / 10), 4); g = gap(KNOWN); t = (kind == "clean") & (test | strange); q = g > out["out_cut"]
R["photo, species not on the list"] = dict(auc=round(roc_auc_score(strange[t], g[t]), 3), strangers_flagged=round(float(q[t & strange].mean()), 3), listed_species_flagged=round(float(q[t & ~strange].mean()), 3))
z = np.load(RAW / "sound_emb.npz"); M = pd.read_csv(RAW / "sound_manifest.csv"); k = z["kind"] == "clean"
if "again" in z.files: k &= z["again"] == 0
r = z["win_rec"][z["i"][k]]; W = pd.DataFrame(z["own"][k]).groupby(r).max(); code = M.code.to_numpy().astype(str)[W.index]; split = M.split.to_numpy()[W.index]; Z = W.to_numpy(); ok = np.isin(code, CODES) & np.isfinite(Z).any(1); Z, code, split = np.where(np.isfinite(Z), Z, -20)[ok], code[ok], split[ok]; y = np.array([CODES.index(c) for c in code]); strange = np.isin(code, STRANGERS); cal = (split == "cal") & ~strange; out["sound_scale"] = round(fit(Z[cal], y[cal]), 3); top = Z.argmax(1) == y; test = ~np.isin(split, ["train", "cal"]); R["sound, 48 labels"] = dict(known=round(bal(test & ~strange), 3), never_taught=round(bal(strange), 3))
(ROOT / "models/anylist.json").write_text(json.dumps(out, indent=1)); (ROOT / "outputs/eval_anylist.json").write_text(json.dumps(R, indent=1)); print(json.dumps(out), json.dumps(R, indent=1))
