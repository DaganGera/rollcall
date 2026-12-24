"""Choose the leftover cut-offs without the real strangers: in calibration pairs of two known species, pretend only the louder one was recognised."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parents[1]))
import numpy as np; from sklearn.metrics import roc_auc_score; from rollcall.leftover import cell_probs, explain; from rollcall.species import KNOWN
R = Path(__file__).parents[1] / "data/raw"; K = len(KNOWN); z = np.load(R / "sound_emb.npz"); s = np.load(R / "sound_stage1.npz"); s2 = np.load(R / "sound_stage2.npz"); kind, y, sp, P = z["kind"], s["y"], s["sp"], s["P"][:, :K]; C = np.load(R / "sound_cells.npz")["cells"]
def auc(a, b): return roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])
def study(pos, neg, all_heard):
    i = np.where(pos | neg)[0]; Q = cell_probs(C[i].astype(np.float32), s2["W"], s2["b"]); h = np.zeros((len(i), K), bool); h[np.arange(len(i)), P[i].argmax(1)] = True
    if all_heard: h |= P[i] > .5
    p = pos[i]; an = 1 - Q[..., K]; mine = (Q[..., :K] * h[:, None]).sum(2) / np.maximum(an, 1e-6); o = {}
    for a in (.3, .5, .7, .85):
        for b in (.2, .35, .5): v = explain(None, Q, h, a, b)[1].mean(1); o[a, b] = auc(v[p], v[~p])
    v = (an * (1 - mine)).mean(1); o["soft"] = auc(v[p], v[~p]); v = np.sort(an * (1 - mine), 1)[:, -16:].mean(1); o["soft, best 16"] = auc(v[p], v[~p]); v = np.sort(an * (1 - mine), 1)[:, -8:].mean(1); o["soft, best 8"] = auc(v[p], v[~p]); return {k: round(float(x), 3) for k, x in o.items()}
print("proxy (calibration, no strangers):", study((kind == "pair") & (sp == "cal"), (kind == "noisy") & (sp == "cal"), False)); print("real strangers (reported only):   ", study(kind == "known+stranger", (kind == "noisy") & (sp == "test") & (y >= 0), True))
