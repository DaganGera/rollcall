"""Calibrate the stranger detector and write the final model files.

The stranger detector is taught with pseudo-strangers: groups of known species are hidden from the heads, and it learns which
signals give them away on calibration clips. The ten real strangers are only ever used to score the finished system.
Usage: build_brain.py sound|image
"""
import sys, json, warnings; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1])); warnings.filterwarnings("ignore")
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from rollcall.heads import unit, adam_linear, knn_novelty, fit_temperature, conformal_p, benjamini_hochberg
from rollcall.leftover import fit_cells, listen
from rollcall.predict import signals, strangeness, presence, rival, K, FM, GM
from rollcall.species import SPECIES, KNOWN, STRANGERS
ROOT = Path(__file__).parents[1]; RAW = ROOT / "data/raw"; NAMES = ["low top probability", "small margin", "entropy", "nearest neighbour", "8 neighbours", "leftover"]; R = {}
def auc(a, b): return round(float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])), 4)
ORDER = np.random.default_rng(5).permutation(K); FOLDS = 6


def scorer(X, t):
    mu, sd = X.mean(0), X.std(0) + 1e-9; m = LogisticRegression(C=.2, class_weight="balanced", max_iter=3000).fit((X - mu) / sd, t); return dict(nov_mu=mu, nov_sd=sd, nov_w=m.coef_[0], nov_b=m.intercept_[0])


def finish(kind, B, F, y, sp, clean, P, pseudo, real=True):
    st, te, ca = (sp == "stranger") & clean & real, (sp == "test") & (y >= 0) & clean, (sp == "cal") & (y >= 0) & clean; N = strangeness(F, B); R["single signals, stranger vs known AUC"] = {NAMES[i]: auc(F[st, i], F[te, i]) for i in range(F.shape[1])}; R["combined, stranger vs known AUC"] = auc(N[st], N[te]); B["nov_cal"] = np.sort(N[ca]); p = conformal_p(N, N[ca]); ts = np.where(st | te)[0]; hit = benjamini_hochberg(p[ts], .1); R["strangers flagged at 10% false-discovery target"] = round(float(hit[st[ts]].mean()), 4); R["actual false-discovery rate"] = round(float(te[ts][hit].mean()) if hit.any() else 0, 4)
    Q = P[st] / P[st].sum(1, keepdims=True); print(json.dumps(R, indent=1)); np.savez_compressed(ROOT / f"models/{kind}_brain.npz", **B); np.savez(RAW / f"{kind}_final.npz", strange=N, F=F, ps_strange=strangeness(pseudo[0], B), ps_top=1 - pseudo[0][:, 0], ps_hidden=pseudo[1]); (ROOT / f"outputs/eval_{kind}_strangers.json").write_text(json.dumps(R, indent=1))


def sound():
    z = np.load(RAW / "sound_emb.npz"); s1, s2 = np.load(RAW / "sound_stage1.npz"), np.load(RAW / "sound_stage2.npz"); c = np.load(RAW / "sound_cells.npz"); kind, wi, wj, y, sp, U, P = z["kind"], z["i"], z["j"], s1["y"], s1["sp"], s1["U"], s1["P"]; C = c["cells"].astype(np.float32)
    ki = [i for i, s in enumerate(SPECIES) if s["role"] == "known"]; ok = z["own_idx"][ki] >= 0; own = np.where(ok, z["own"][:, ki], 0); cln = kind == "clean"; r, pk = y >= 0, kind == "pair"; ly = np.full(len(z["win_rec"]), -1); ly[wi[cln]] = y[cln]; lab2 = np.full(len(y), -1); lab2[pk] = ly[wj[pk]]
    X = unit(U + float(s1["alpha"]) * (unit(U @ s1["D"]) - U)) * 20; Y = np.zeros((len(y), K + 1), np.float32); Y[np.where(r)[0], y[r]] = 1; Y[np.where(pk)[0], lab2[pk]] = 1; Y[r | (y == -1), K] = 1; T = (sp == "train") & np.isin(kind, ["clean", "noisy", "pair", "noise"]) & (y != -1)
    def fold(k):
        hid = np.isin(np.arange(K), ORDER[k::FOLDS]); bad = (r & hid[np.maximum(y, 0)]) | (pk & hid[np.maximum(lab2, 0)]); tr = T & ~bad; W, b = adam_linear(X[tr], Y[tr], multilabel=True, epochs=8, l2=2e-4); e = np.where((sp == "cal") & r & np.isin(kind, ["clean", "noisy"]))[0]; S = expit((X[e] @ W + b)[:, :K] * s1["ba"] + own[e] * s1["bl"] + s1["bs"]); S[:, hid] = 1e-6
        t2 = tr & np.isin(kind, ["clean", "noise"]); cW, cb = fit_cells(C[t2], np.where(y[t2] < 0, K, y[t2]), K, rounds=2, max_cells=90000); return signals(S / S.sum(1, keepdims=True), U[e], U[tr & cln], [listen(C[e], S, cW, cb)["amount"]]), hid[y[e]]
    with ThreadPoolExecutor(3) as ex: o = list(ex.map(fold, range(FOLDS)))
    B = scorer(np.concatenate([a for a, _ in o]), np.concatenate([b for _, b in o])); B.update({k: s1[k] for k in ("D", "W", "b", "alpha", "ba", "bl", "bs")}, cW=s2["W"], cb=s2["b"], bank=U[T & cln], pmean=c["mean"], pcomp=c["comp"], perch_idx=np.where(ok, z["own_idx"][ki], 0), perch_ok=ok.astype(np.float32))
    S = P[:, :K]; am = np.concatenate([listen(C[i], S[i], B["cW"], B["cb"])["amount"] for i in np.array_split(np.arange(len(S)), 20)]); F = np.concatenate([signals(S[i] / np.maximum(S[i].sum(1, keepdims=True), 1e-6), U[i], B["bank"], [am[i]]) for i in np.array_split(np.arange(len(S)), 20)]); ns, kn = (kind == "noise") & (sp == "cal"), (sp == "cal") & r & np.isin(kind, ["clean", "noisy"])
    R["animal cut"], R["leftover cut"] = round(float(np.quantile(P[ns, K], .95)), 4), round(float(np.quantile(am[kn], .95)), 4); h = kind == "known+stranger"; R["hidden stranger under a known call: found"] = round(float((am[h] > R["leftover cut"]).mean()), 4); q = (sp == "test") & r & np.isin(kind, ["clean", "noisy"]); R["hidden stranger: false alarms"] = round(float((am[q] > R["leftover cut"]).mean()), 4); finish("sound", B, F, y, sp, cln, S, [np.concatenate(v) for v in zip(*o)])


def image():
    z = np.load(RAW / "image_emb.npz"); s = np.load(RAW / "image_stage1.npz"); nm = np.load(RAW / "image_names.npz"); from rollcall.species import INFO
    y, sp, U, kind = s["y"], s["sp"], s["U"], z["kind"]; T_ = unit(nm["emb"].astype(np.float32)); names = nm["names"].tolist(); ix = np.array([names.index(INFO[c]["sci"]) for c in KNOWN]); own = T_[ix]; NAMES[5] = "rival species name"; hidden_names = np.isin(names, [INFO[c]["sci"] for c in STRANGERS])
    def listed(j): m = np.zeros(len(names), bool); m[ix[j]] = True; return m
    best = str(s["best"]); zs, den = "names" in best, "denoiser" in best; X = np.hstack([U * 20, U @ own.T * 20]) if zs else (unit(U @ s["D"]) if den else U) * 20; tr = (sp == "train") & (y >= 0); Y = np.eye(K, dtype=np.float32)[np.maximum(y, 0)]; e = np.where((sp == "cal") & (y >= 0))[0]
    def fold(k):
        hid = np.isin(np.arange(K), ORDER[k::FOLDS]); t = tr & ~hid[np.maximum(y, 0)]; keep = np.r_[np.ones(U.shape[1], bool), ~hid] if zs else np.ones(X.shape[1], bool); W, b = adam_linear(X[t][:, keep], Y[t], epochs=10, l2=2e-4); z_ = X[e][:, keep] @ W + b; z_[:, hid] = -30; return signals(softmax(z_, 1), U[e], U[t & (kind == "clean")], [rival(U[e], T_, listed(~hid))]), hid[y[e]]
    with ThreadPoolExecutor(3) as ex: o = list(ex.map(fold, range(FOLDS)))
    B = scorer(np.concatenate([a for a, _ in o]), np.concatenate([b for _, b in o])); Zc = X @ s["W"] + s["b"]; ca = (sp == "cal") & (y >= 0); t = fit_temperature(Zc[ca], y[ca]); P = softmax(Zc / t, 1); R["temperature"] = t; B.update(D=s["D"], W=s["W"], b=s["b"], den=den, zs=zs, T=t, names=own, bank=U[tr & (kind == "clean")], all_names=T_.astype(np.float16), all_labels=np.array(names), all_groups=nm["group"]); B["listed"] = listed(np.ones(K, bool)); F = signals(P, U, B["bank"], [rival(U, T_, B["listed"])]); F2 = F.copy(); F2[:, 5] = rival(U, T_[~hidden_names], B["listed"][~hidden_names]); N2 = strangeness(F2, B)
    import pandas as pd; M = pd.read_csv(RAW / "image_manifest.csv"); code = M.code.to_numpy()[z["idx"]]; d = np.clip(z["det"][:, 0].astype(float), .005, .995); ld = np.log(d / (1 - d)); cam = np.isin(code, ["cct_coyote", "cct_raccoon", "cct_deer"]); emp = code == "empty"; g = np.where(tr, 0, np.where(cam, 1, np.where(emp & (sp == "train"), 2, -1))); u = g >= 0; w = np.array([1., 1., 2.])[g[u]] / np.bincount(g[u])[g[u]]; w = w / w.mean()
    m = LogisticRegression(C=.3, max_iter=3000).fit(np.hstack([U[u] * 10, ld[u, None]]), g[u] < 2, sample_weight=w); B.update(pW=m.coef_[0][:-1].astype(np.float32), pd=m.coef_[0][-1], pb=m.intercept_[0]); pr = presence(U, d, B); R["present cut"] = round(float(np.quantile(pr[emp & (sp == "cal")], .93)), 4); new = np.isin(code, ["cct_opossum", "cct_bobcat", "cct_skunk", "cct_rabbit"])
    for k in ("clean", "night", "blur", "blocked"): q = kind == k; e_ = pr[emp & (sp == "test") & q]; R[f"animal present vs empty AUC, {k}"] = dict(known=auc(pr[(sp == "test") & (y >= 0) & q], e_), new_trail_camera_animals=auc(pr[new & q], e_), detector_alone_on_known=auc(d[(sp == "test") & (y >= 0) & q], e_ * 0 + d[emp & (sp == "test") & q]))
    cl = kind == "clean"; R["stranger vs known AUC if the name list lacked the hidden species"] = auc(N2[cl & (sp == "stranger") & np.isin(code, STRANGERS)], N2[cl & (sp == "test") & (y >= 0)])
    finish("image", B, F, y, sp, kind == "clean", P, [np.concatenate(v) for v in zip(*o)], np.isin(code, STRANGERS))


if __name__ == "__main__": {"sound": sound, "image": image}[sys.argv[1]]()
