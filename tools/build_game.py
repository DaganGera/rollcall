"""The guessing game on the dashboard: real confirmed sites, answered by models that never saw the site being asked about."""
import sys, json, warnings; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, str(Path(__file__).parents[1])); sys.path.insert(0, str(Path(__file__).parent)); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from validate_ghost import D, g, fold
ROOT = Path(__file__).parents[1]
if __name__ == "__main__":
    with ProcessPoolExecutor(5) as ex: R = list(ex.map(fold, [(0, k, b) for b in (0, 1) for k in range(5)]))
    q = np.zeros((2, len(g)))
    for _, b, te, a, _ in R: q[b, te] = a[te]
    q = q.mean(0).reshape(-1, 4); z = g.z.to_numpy().reshape(-1, 4); raw = g.raw.to_numpy().reshape(-1, 4); site, sp = g.site_id.to_numpy()[::4], g.species_id.to_numpy()[::4]
    hours = (D["surveys"].groupby(["site_id", "wave"]).active.sum() / 60).unstack().fillna(0)
    ask = np.isfinite(z).all(1) & (z[:, 0] == 1) & (raw[:, 0] == 1) & (raw[:, 3] == 0); gone = z[ask][:, 3] == 0; says = q[ask][:, 3] < .5
    out = dict(cases=int(ask.sum()), truly_gone=int(gone.sum()), system_right=int((says == gone).sum()), rounds=[])
    for i in np.flatnonzero(ask):
        rows = np.flatnonzero(site == site[i]); out["rounds"].append(dict(site=site[i], species=sp[i], heard=[raw[r].astype(int).tolist() for r in rows], row=int(np.flatnonzero(rows == i)[0]), hours=[round(float(x), 1) for x in hours.loc[site[i]]], gone=bool(z[i, 3] == 0), there=round(float(q[i, 3]), 2)))
    (ROOT / "outputs/game.json").write_text(json.dumps(out, separators=(",", ":"))); print({k: v for k, v in out.items() if k != "rounds"}); print(out["rounds"][:2])
