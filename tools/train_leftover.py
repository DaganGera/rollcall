"""Does taking known species out of a recording reveal a stranger better than ordinary novelty scores? Measured, not assumed."""
import sys, json, warnings; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1])); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from rollcall.heads import unit, knn_novelty
from rollcall.leftover import fit_cells, cell_probs, part, explain
from rollcall.species import KNOWN
ROOT = Path(__file__).parents[1]; K = len(KNOWN); R = {}
def auc(a, b): return round(float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])), 4)
z = np.load(ROOT / "data/raw/sound_emb.npz"); c = np.load(ROOT / "data/raw/sound_cells.npz"); s = np.load(ROOT / "data/raw/sound_stage1.npz"); kind, wi, wj = z["kind"], z["i"], z["j"]; y, sp, P = s["y"], s["sp"], s["P"]; C = c["cells"].astype(np.float32); print(C.shape)
tr = (sp == "train") & np.isin(kind, ["clean", "noise"]) & (y != -1); lab = np.where(y == -2, K, y); W, b = fit_cells(C[tr], lab[tr], K); Q = np.concatenate([cell_probs(C[i:i + 1000], W, b) for i in range(0, len(C), 1000)]); print("cells fitted")
k0 = tr & (kind == "clean"); own = np.zeros((len(C), K), bool); own[np.where(k0)[0], y[k0]] = True; animal, _ = explain(C, Q, own); bank = part(C[k0], animal[k0]); full = unit(C.mean(1)); bankfull = full[k0]
top = np.zeros((len(C), K), bool); top[np.arange(len(C)), P[:, :K].argmax(1)] = True; heard = top | (P[:, :K] > .5)
an, left = explain(C, Q, heard); L = part(C, left); share = left.sum(1) / 64; ln = np.where(left.sum(1) >= 3, knn_novelty(L, bank, 5), 0)
base = {"1 - top probability": 1 - P[:, :K].max(1), "distance, whole clip": knn_novelty(full, bankfull, 5), "distance, animal part only": np.where(an.sum(1) >= 3, knn_novelty(part(C, an), bank, 5), 0), "leftover: distance": ln, "leftover: share of clip": share, "leftover: distance x share": ln * np.sqrt(share)}
ks, kn, kk = kind == "known+stranger", (kind == "noisy") & (sp == "test") & (y >= 0), (kind == "pair") & (sp == "test"); cs, ck = (kind == "clean") & (sp == "stranger"), (kind == "clean") & (sp == "test")
for n, v in base.items(): R[n] = dict(stranger_alone_vs_known=auc(v[cs], v[ck]), hidden_stranger_vs_known_in_noise=auc(v[ks], v[kn]), hidden_stranger_vs_two_knowns=auc(v[ks], v[kk])); print(f"{n:30s}", R[n])
row = np.full(len(z["win_rec"]), -1); cl = np.where(kind == "clean")[0]; row[wi[cl]] = cl; t = np.where(ks & (left.sum(1) >= 3))[0]; ref = part(C, an)[row[wj[t]]]; R["similarity of the leftover to the hidden animal alone"] = round(float((L[t] * ref).sum(1).mean()), 4); R["similarity of the whole clip to the hidden animal alone"] = round(float((full[t] * ref).sum(1).mean()), 4); print(R)
np.savez(ROOT / "data/raw/sound_stage2.npz", W=W, b=b, bank=bank, ln=ln, share=share, left=left, an=an, **{"f_" + str(i): v for i, v in enumerate(base.values())}); (ROOT / "outputs/eval_leftover.json").write_text(json.dumps(R, indent=1))
