"""Offline server: the dashboard and the prediction API. Run: python -m rollcall.server"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
ROOT = Path(__file__).parents[1]; OUT = ROOT / "outputs"
app = FastAPI(title="Roll Call", docs_url="/docs")
app.mount("/web", StaticFiles(directory=ROOT / "web"), name="web")


@app.get("/")
def home(): return FileResponse(ROOT / "web/index.html")


def proof():
    rows = []; p = OUT / "validate_ghost.json"; b = OUT / "bench_ghost.csv"
    if p.exists():
        v = json.loads(p.read_text()); f = lambda x: f"{x:.0%}"
        rows += [["When it says a species was lost, it was", f(v["loss_precision"]), f(v["raw_loss_precision"]) + " (raw records)"], ["Average error in a species trend, in points", f"{v['trend_error_all'] * 100:.1f}", f"{v['raw_trend_error_all'] * 100:.1f} (raw records)"], ["90% trend intervals that contain the truth", f(v["interval_cover_all"]), "none given"], ["Species present or absent, correct", f(v["accuracy"]), "none measured"]]
    if b.exists():
        t = pd.read_csv(b).set_index(["condition", "model"])
        rows += [["Error score with silently muted sensors (log loss, lower is better)", f"{t.loc[('muted', 'full'), 'logloss']:.3f}", f"{t.loc[('muted', 'no roll call'), 'logloss']:.3f} (same model, no roll call)"]]
    m = OUT / "proof_main.json"
    return rows + (json.loads(m.read_text()) if m.exists() else [])


@app.get("/api/ghost")
def ghost():
    o = OUT / "ghost"; q = pd.read_csv(o / "occupancy_probabilities.csv"); v = pd.read_csv(o / "site_species_verdicts.csv"); s = pd.read_csv(o / "sensor_roll_call.csv"); summ = json.loads((o / "summary.json").read_text())
    n = len(summ["species"]); sites = q.iloc[::4 * n][["site_id", "region"]].reset_index(drop=True); order = sites.sort_values(["region", "site_id"], key=lambda c: c.map({"NORTH": 0, "CENTRAL": 1, "SOUTH": 2}).fillna(c) if c.name == "region" else c).index.to_numpy()
    cells = np.concatenate([np.arange(n) + i * n for i in order]); Q, R = q.probability.to_numpy().reshape(-1, 4), q.detected_raw.to_numpy().reshape(-1, 4)
    return JSONResponse(dict(species=[dict(id=a, guild=b) for a, b in zip(summ["species"], summ["guild"])], sites=[dict(id=sites.site_id[i], region=sites.region[i]) for i in order], q=Q[cells].round(3).tolist(), raw=R[cells].tolist(), verdict=v.verdict.to_numpy()[cells].tolist(), trends=pd.read_csv(o / "trend_verdicts.csv").to_dict("records"), field=pd.read_csv(o / "field_plan.csv").to_dict("records"), sensors=s.head(8).to_dict("records"), proof=proof()))


def main():
    import uvicorn; uvicorn.run(app, host="127.0.0.1", port=8791, log_level="warning")


if __name__ == "__main__": main()
