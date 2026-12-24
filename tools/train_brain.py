"""Train and test the recognition heads, the denoiser, leftover listening and novelty calibration on frozen embeddings.

Usage: train_brain.py sound|image     Writes models/<kind>_brain.npz and outputs/eval_<kind>.json
"""
import sys, json, warnings; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1])); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.special import expit, softmax
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.linear_model import LogisticRegression
from rollcall.heads import unit, adam_linear, ridge_map, knn_novelty, conformal_p
from rollcall.species import SPECIES, KNOWN, INFO
ROOT = Path(__file__).parents[1]; K = len(KNOWN); KI = {c: i for i, c in enumerate(KNOWN)}; FAM = sorted({INFO[c]["family"] for c in KNOWN}); GRP = ["bird", "mammal", "amphibian"]
famM = np.array([[INFO[c]["family"] == f for f in FAM] for c in KNOWN], np.float32); grpM = np.array([[INFO[c]["group"] == g for g in GRP] for c in KNOWN], np.float32); R = {}
def auc(pos, neg): return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))
def say(k, v): R[k] = round(float(v), 4) if isinstance(v, (int, float, np.number)) else v; print(f"{k:58s}", R[k], flush=True)
def acc(p, y): return (p.argmax(1) == y).mean()
def bal(p, y): return np.mean([(p.argmax(1)[y == c] == c).mean() for c in np.unique(y)])


def novelty_features(E, P, bank, own=None):
    s = np.sort(P, 1); f = [1 - s[:, -1], -(s[:, -1] - s[:, -2]), -(P * np.log(P + 1e-9)).sum(1), knn_novelty(E, bank, 1), knn_novelty(E, bank, 8)]
    return np.stack(f, 1)


def pseudo_stranger_scorer(fit_predict, Etr, ytr, Eca, yca, folds=6, extra=None):
    """Hide groups of known species, then learn which signals reveal a species the model was never shown."""
    X, t = [], []; order = np.random.default_rng(5).permutation(K)
    for k in range(folds):
        hid = np.isin(np.arange(K), order[k::folds]); tr = ~hid[ytr]; P = fit_predict(tr, Eca, hid); X.append(novelty_features(Eca, P, Etr[tr])); t.append(hid[yca])
    X, t = np.concatenate(X), np.concatenate(t); mu, sd = X.mean(0), X.std(0) + 1e-9; m = LogisticRegression(C=.3, class_weight="balanced", max_iter=2000).fit((X - mu) / sd, t); return mu, sd, m.coef_[0], m.intercept_[0]


def sound():
    z = np.load(ROOT / "data/raw/sound_emb.npz"); c = np.load(ROOT / "data/raw/sound_cells.npz"); M = pd.read_csv(ROOT / "data/raw/sound_manifest.csv"); kind, wi, wj, rec = z["kind"], z["i"], z["j"], z["win_rec"]; emb = z["emb"].astype(np.float32); own = z["own"][:, [i for i, s in enumerate(SPECIES) if s["role"] == "known"]]
    code = M.code.to_numpy()[rec]; split = M.split.to_numpy()[rec]; lab = np.array([KI.get(x, -1) for x in code]); known_perch = np.array([z["own_idx"][i] >= 0 for i, s in enumerate(SPECIES) if s["role"] == "known"]); own = np.where(known_perch, own, 0)
    sp = np.where(kind == "noise", z["noise_split"][np.where(kind == "noise", wj, 0)], split[np.maximum(wi, 0)]); y = np.where(kind == "noise", -2, lab[np.maximum(wi, 0)]); clean = np.where(kind == "clean")[0]; row_of_win = np.full(len(rec), -1); row_of_win[wi[clean]] = clean
    say("windows", len(emb)); say("recordings", len(M)); say("recordings per split", M.split.value_counts().to_dict())
    U = unit(emb); noisy_tr = (kind == "noisy") & (sp == "train")
    # self-supervised denoiser: no species labels are used, only "this is the same moment, with rain on it"
    A = np.vstack([U[noisy_tr], U[(kind == "clean") & (sp == "train")]]); B = np.vstack([U[row_of_win[wi[noisy_tr]]], U[(kind == "clean") & (sp == "train")]]); D = ridge_map(A, B, .3)
    Y = np.zeros((len(emb), K + 1), np.float32); real = y >= 0; Y[np.where(real)[0], y[real]] = 1; Y[real | (y == -1), K] = 1; pk = kind == "pair"; Y[np.where(pk)[0], lab[wj[pk]]] = 1
    tr = (sp == "train") & np.isin(kind, ["clean", "noisy", "pair", "noise"]) & (y != -1); cnt = Y[tr][:, :K].sum(0); w = np.ones(len(emb), np.float32); w[real] = np.clip((cnt.mean() / np.maximum(cnt, 1))[y[real]], .3, 4) ** .5; w[kind == "noise"] = 2
    res = {}
    def feats(al): return unit(U + al * (unit(U @ D) - U)) * 20
    def report(n, P):
        te = lambda k: (kind == k) & (sp == "test") & (y >= 0); a = te("clean"); q = te("noisy"); r = pd.DataFrame(P[a]).groupby(rec[wi[a]]).max(); ry = np.array([KI[M.code[i]] for i in r.index]); o = dict(window=acc(P[a], y[a]), window_noisy=acc(P[q], y[q]), noisy_minus5dB=acc(P[q & (z["snr"] == -5)], y[q & (z["snr"] == -5)]), recording=acc(r.to_numpy(), ry), recording_balanced=bal(r.to_numpy(), ry)); p2 = te("pair"); T = Y[p2][:, :K]; top2 = np.argsort(-P[p2], 1)[:, :2]; o["overlap_both_found"] = np.mean([T[i, t].sum() == 2 for i, t in enumerate(top2)]); o["overlap_map"] = average_precision_score(T[:, T.sum(0) > 0], P[p2][:, T.sum(0) > 0], average="macro"); res[n] = {k: round(float(v), 4) for k, v in o.items()}; print(n, res[n], flush=True)
    report("perch zero-shot (baseline)", np.where(known_perch, own, -99)); models = {}
    ca = (sp == "cal") & (y >= 0) & np.isin(kind, ["clean", "noisy", "pair"]); ok = known_perch; Yc = Y[ca][:, :K]
    def blend(Z):   # how far to trust the trained head against Perch's own opinion, fitted on calibration recordings
        a, l, s = np.ones(K), np.zeros(K), np.zeros(K)
        for g, use in ((ok, True), (~ok, False)):
            u = g if use else ok; f = np.stack([Z[ca][:, :K][:, u].ravel()] + ([own[ca][:, u].ravel()] if use else []), 1); m = LogisticRegression(C=10, max_iter=500).fit(f, Yc[:, u].ravel()); a[g], s[g] = m.coef_[0][0], m.intercept_[0]
            if use: l[g] = m.coef_[0][1]
        return a, l, s
    for al in (0., .3, .6, 1.):
        X = feats(al); W, b = adam_linear(X[tr], Y[tr], w[tr], multilabel=True, epochs=14, l2=2e-4); Z = X @ W + b; report(f"head, denoise {al}", Z[:, :K]); a, l, s = blend(Z); P = np.hstack([expit(Z[:, :K] * a + own * l + s), expit(Z[:, K:])]); models[f"head + Perch blend, denoise {al}"] = (al, W, b, P, a, l, s); report(f"head + Perch blend, denoise {al}", P[:, :K])
    single = (sp == "cal") & (y >= 0) & np.isin(kind, ["clean", "noisy"]); score = {n: acc(m[3][single][:, :K], y[single]) for n, m in models.items()}; print("calibration accuracy", score); best = max(score, key=score.get); al, W, b, P, ba, bl, bs = models[best]; print("blend", ba[ok][0], bl[ok][0], bs[ok][0]); say("chosen on calibration split", best); R["recognition"] = res
    a = (kind == "noise") & (sp == "test"); q = (kind == "clean") & np.isin(sp, ["test", "stranger"]); say("animal vs environmental noise AUC", auc(P[q][:, K], P[a][:, K])); q2 = (kind == "noisy") & np.isin(sp, ["test", "stranger"]); say("animal in noise vs noise AUC", auc(P[q2][:, K], P[a][:, K]))
    np.savez(ROOT / "data/raw/sound_stage1.npz", P=P, U=U, y=y, sp=sp.astype(str), D=D, W=W, b=b, alpha=al, ba=ba, bl=bl, bs=bs); (ROOT / "outputs/eval_sound.json").write_text(json.dumps(R, indent=1))


def image():
    z = np.load(ROOT / "data/raw/image_emb.npz"); M = pd.read_csv(ROOT / "data/raw/image_manifest.csv"); idx, kind, det = z["idx"], z["kind"], z["det"]; U = unit(z["emb"].astype(np.float32)); code, sp, role = M.code.to_numpy()[idx], M.split.to_numpy()[idx], M.role.to_numpy()[idx]; y = np.array([KI.get(c, -1) for c in code]); nm = np.load(ROOT / "data/raw/image_names.npz"); T = unit(nm["emb"].astype(np.float32)); names = nm["names"].tolist(); mine = [names.index(INFO[c]["sci"]) for c in KNOWN]
    say("photos", len(M)); say("photos per split", M[M.role == "known"].split.value_counts().to_dict()); tr = (sp == "train") & (y >= 0); cnt = np.bincount(y[tr], minlength=K); w = np.clip(cnt.mean() / np.maximum(cnt, 1), .3, 4)[np.maximum(y, 0)] ** .5; Y = np.eye(K, dtype=np.float32)[np.maximum(y, 0)]; ZS = U @ T[mine].T; res = {}
    def report(n, P): res[n] = {k: round(float(acc(P[(kind == k) & (sp == "test") & (y >= 0)], y[(kind == k) & (sp == "test") & (y >= 0)])), 4) for k in ("clean", "night", "blur", "blocked")}; a = (kind == "clean") & (sp == "test") & (y >= 0); res[n]["clean_balanced"] = round(float(bal(P[a], y[a])), 4); print(n, res[n], flush=True)
    report("names only, after night school", ZS); ev = ROOT / "outputs/eval_night.json"; res.update({"BioCLIP 2 as published, names only": {k: v["before"] for k, v in json.loads(ev.read_text()).items() if isinstance(v, dict)}} if ev.exists() else {}); cl = kind == "clean"; assert (np.diff(idx[tr & cl]) > 0).all(), "clean photos must be in order"; D = ridge_map(np.vstack([U[tr & ~cl], U[tr & cl]]), np.vstack([U[tr & cl][np.searchsorted(idx[tr & cl], idx[tr & ~cl])], U[tr & cl]]), .3); models = {}
    for n, X, t in (("head, clean photos only", U * 20, tr & cl), ("head, degraded photos too", U * 20, tr), ("head + denoiser", unit(U @ D) * 20, tr), ("head + species names", np.hstack([U * 20, ZS * 20]), tr)): W, b = adam_linear(X[t], Y[t], w[t], epochs=20, l2=2e-4); P = softmax(X @ W + b, 1); models[n] = (W, b, P); report(n, P)
    ca = (sp == "cal") & (y >= 0); best = max(models, key=lambda n: acc(models[n][2][ca], y[ca])); say("chosen on calibration split", best); R["recognition"] = res; W, b, P = models[best]
    e = (code == "empty") & cl; an = (role != "empty") & cl; say("detector: animal vs empty AUC, clean", auc(det[(role == "foreign") & cl, 0], det[e, 0])); [say(f"detector: animal vs empty AUC, {k}", auc(det[(role == "foreign") & (kind == k), 0], det[(code == "empty") & (kind == k), 0])) for k in ("night", "blur", "blocked")]
    np.savez(ROOT / "data/raw/image_stage1.npz", P=P, U=U, y=y, sp=sp.astype(str), D=D, W=W, b=b, best=best); (ROOT / "outputs/eval_image.json").write_text(json.dumps(R, indent=1))


if __name__ == "__main__": {"sound": sound, "image": image}[sys.argv[1]]()
