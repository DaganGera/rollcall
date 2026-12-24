"""Ecological correlations from sites with confirmed truth only. The corrected probabilities use habitat as an input, so correlating them with habitat would be circular."""
import sys, json; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))
import numpy as np, pandas as pd
from rollcall.ghost_data import load
from rollcall.heads import benjamini_hochberg
ROOT = Path(__file__).parents[1]; H = {"canopy_fraction": "Canopy cover", "fragmentation": "Fragmentation", "disturbance_index": "Disturbance", "water_availability": "Water"}; rng = np.random.default_rng(0)
q = pd.read_csv(ROOT / "outputs/ghost/occupancy_probabilities.csv")
D = load(ROOT / "data/ghost")["grid"].copy(); D["w"] = D.wave.astype(str).str[-1].astype(int); q["w"] = q.wave.astype(str).str[-1].astype(int); q = q[q.split != "BLIND"][["site_id", "species_id", "w", "detected_raw"]].merge(pd.read_csv(ROOT / "data/ghost/reference_occupancy.csv").assign(w=lambda t: t.wave.str[-1].astype(int))[["site_id", "species_id", "w", "occupied"]], on=["site_id", "species_id", "w"]); D = D[["site_id", "species_id", "w", *H]].merge(q, on=["site_id", "species_id", "w"]).dropna(); S = D.site_id.unique(); rows = []
def corr(t, a, b): return float(np.corrcoef(t[a], t[b])[0, 1]) if t[a].std() and t[b].std() else 0.
for s, t in D.groupby("species_id"):
    m = t.groupby("site_id")[[*H, "occupied", "detected_raw"]].mean()      # one row per site, so repeated surveys do not count as extra evidence
    for h, n in H.items():
        r, w = corr(m, h, "occupied"), corr(m, h, "detected_raw"); perm = np.array([np.corrcoef(rng.permutation(m[h]), m.occupied)[0, 1] for _ in range(2000)]); pw = np.array([np.corrcoef(rng.permutation(m[h]), m.detected_raw)[0, 1] for _ in range(2000)]); rows.append(dict(species=s, habitat=n, truth=round(r, 3), raw=round(w, 3), p=float((1 + (abs(perm) >= abs(r)).sum()) / 2001), p_raw=float((1 + (abs(pw) >= abs(w)).sum()) / 2001)))
T = pd.DataFrame(rows); T["real"] = benjamini_hochberg(T.p.to_numpy(), .1); T["seen"] = benjamini_hochberg(T.p_raw.to_numpy(), .1); o = dict(sites=len(S), links=T.to_dict("records"), real=int(T.real.sum()), found=int((T.real & T.seen).sum()), false=int((~T.real & T.seen).sum())); (ROOT / "outputs/links.json").write_text(json.dumps(o)); print({k: v for k, v in o.items() if k != "links"}); print(T[T.real | T.seen].to_string(index=False))
