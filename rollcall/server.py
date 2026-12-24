"""Offline server: the dashboard and the prediction API. Run: python -m rollcall.server"""
import json
from pathlib import Path, PurePath
import numpy as np, pandas as pd
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from . import stress, teach, anylist
from .field import Mission
from .notes import check as note_check
from .predict import predict, plain, num, SOUND_EXT, IMAGE_EXT
ROOT = Path(__file__).parents[1]; OUT = ROOT / "outputs"
app = FastAPI(title="Varugai", docs_url="/docs")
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
    o = OUT / "ghost"; q = pd.read_csv(o / "occupancy_probabilities.csv"); v = pd.read_csv(o / "site_species_verdicts.csv"); summ = json.loads((o / "summary.json").read_text())
    n = len(summ["species"]); sites = q.iloc[::4 * n][["site_id", "region"]].reset_index(drop=True); order = sites.sort_values(["region", "site_id"], key=lambda c: c.map({"NORTH": 0, "CENTRAL": 1, "SOUTH": 2}).fillna(c) if c.name == "region" else c).index.to_numpy()
    high = pd.read_csv(ROOT / "data/ghost/sites.csv").set_index("site_id").elevation_m.pipe(pd.to_numeric, errors="coerce").pipe(lambda s: s.fillna(s.median())).to_dict()
    cells = np.concatenate([np.arange(n) + i * n for i in order]); Q, R = q.probability.to_numpy().reshape(-1, 4), q.detected_raw.to_numpy().reshape(-1, 4)
    return JSONResponse(dict(species=[dict(id=a, guild=b) for a, b in zip(summ["species"], summ["guild"])], sites=[dict(id=sites.site_id[i], region=sites.region[i], elevation=float(high.get(sites.site_id[i], 0))) for i in order], q=Q[cells].round(3).tolist(), raw=R[cells].tolist(), verdict=v.verdict.to_numpy()[cells].tolist(), trends=pd.read_csv(o / "trend_verdicts.csv").to_dict("records"), field=pd.read_csv(o / "field_plan.csv").fillna({"equipment": ""}).to_dict("records"), regions=pd.read_csv(o / "region_priority.csv").to_dict("records"), sensors=pd.read_csv(o / "equipment_to_check.csv").to_dict("records"), proof=proof()))


SOUND_BREAKS, IMAGE_BREAKS, LIMIT = {"rain", "mute", "short", "clip"}, {"night", "blur", "block"}, 60_000_000


def sample_list(): p = ROOT / "web/samples/samples.json"; return json.loads(p.read_text()) if p.exists() else []


class Visit(BaseModel): site: str; seen: list[str] = []; not_seen: list[str] = []; usable: bool = True


@app.post("/api/visits")
def visits(done: list[Visit]):
    """A practice run of the field work: what these visits would change, and the best plan for what is left. Nothing is stored. The real log is `python -m rollcall.field`."""
    if len(done) > 30: raise HTTPException(422, "At most 30 visits")
    try:
        M = Mission()
        for v in done: M.review(M.result(v.site, "practice", v.seen, v.not_seen, v.usable), "practice reviewer")
        s = M.state()
        if s["left"] < 0: raise ValueError("Those visits cost more than the 30 units")
        t = M.table()
        try: plan, note = M.plan(), ""
        except ValueError as e: plan, note = [], str(e)
    except ValueError as e: raise HTTPException(422, str(e))
    looked = {(v.site, x) for v in done for x in v.seen + v.not_seen}; t = t[[k in looked for k in zip(t.site_id, t.species_id)]]; return dict(left=s["left"], spent=s["spent"], visited=sorted(s["visited"]), changes=t.to_dict("records"), plan=plan, note=note)


@app.get("/api/samples")
def samples(): return [{**{k: v for k, v in s.items() if k not in ("sound", "image")}, "photo": s.get("image")} for s in sample_list()]


def inputs(sound, image, sample):
    s, i = (f.file.read(LIMIT + 1) if f else None for f in (sound, image))
    if any(b and len(b) > LIMIT for b in (s, i)): raise HTTPException(413, "Files must be smaller than 60 MB")
    if sample:
        x = next((x for x in sample_list() if x["id"] == sample), None)
        if not x: raise HTTPException(404, "No such sample")
        s, i = ((ROOT / "web/samples" / x[k]).read_bytes() if x.get(k) else None for k in ("sound", "image"))
    if s is None and i is None: raise HTTPException(422, "Send a recording, a photo or both")
    return s, i


def taught(): return [dict(name=n, sounds=len(v.get("sound", [])), photos=len(v.get("photo", []))) for n, v in teach.load().items()]


@app.get("/api/taught")
def taught_list(): return taught()


@app.post("/api/teach")
def teach_one(name: str = Form(...), sound: UploadFile | None = File(None), image: UploadFile | None = File(None), sample: str = Form("")):
    """Name an animal the system does not know. The example is remembered and used from the next observation on."""
    r = predict(*inputs(sound, image, sample)); got = [(k, r[f]) for k, f in (("sound", "sound"), ("photo", "image")) if r.get(f) and r[f].get("found")]
    if not got: raise HTTPException(422, "No animal was found in that example, so there is nothing to learn from")
    try:
        for k, v in got: name = teach.teach(name, k, v["emb"])
    except ValueError as e: raise HTTPException(422, str(e))
    return dict(name=name, taught=taught())


@app.post("/api/forget")
def forget(name: str = Form("")): teach.forget(name or None); return taught()


@app.post("/api/predict")
def one(sound: UploadFile | None = File(None), image: UploadFile | None = File(None), sample: str = Form(""), elevation: str = Form(""), hour: str = Form(""), habitat: str = Form(""), breaks: str = Form(""), media: bool = Form(True), labels: str = Form("")):
    """Send a recording, a photo or both. Context fields are optional and may be blank or malformed. Give `labels` (separated by commas or lines) to choose from your own list."""
    s, i = inputs(sound, image, sample)
    b = set(breaks.split(","))
    try:
        if s and b & SOUND_BREAKS: s = stress.sound(s, [k for k in ("short", "rain", "clip", "mute") if k in b])
        if i and b & IMAGE_BREAKS: i = stress.image(i, [k for k in ("block", "blur", "night") if k in b])
    except Exception: pass                       # unreadable files go on to the predictor, which explains what is wrong
    if "nosound" in b: s = None
    if "noimage" in b: i = None
    o = predict(s, i, num(elevation), num(hour), habitat or None, media=media); return JSONResponse(plain(o) | anylist.answer(o, labels))


@app.post("/api/batch")
def batch(files: list[UploadFile] = File(...), labels: str = Form("")):
    """Many files at once. Files sharing a name stem are treated as one observation. Unfamiliar ones that seem to be the same animal share a pattern number, and copies name their original."""
    obs = {}
    for f in files:
        p = PurePath(f.filename or "file"); k = "sound" if p.suffix.lower() in SOUND_EXT else "image" if p.suffix.lower() in IMAGE_EXT else None
        if k: obs.setdefault(p.stem if k not in obs.get(p.stem, {}) else p.name, {})[k] = f.file.read(LIMIT)
    from .predict import arranged
    raw = [predict(**o, name=n) for n, o in obs.items()]; rows, _ = arranged(raw); return JSONResponse([{k: v for k, v in r.items() if k not in ("sound", "image")} | anylist.answer(o, labels) for r, o in zip(rows, raw)])


@app.get("/api/strangers")
def strangers():
    p = OUT / "strangers.json"
    if not p.exists(): raise HTTPException(404, "Clusters have not been built yet")
    return JSONResponse(json.loads(p.read_text()))


@app.get("/api/extras")
def extras(): return JSONResponse({k: json.loads((OUT / f"{k}.json").read_text()) if (OUT / f"{k}.json").exists() else None for k in ("links", "silence", "nilgiris", "literature", "game", "adaption", "adaption_cases")})


PLAIN = {"number not in the evidence": "The number {} is not in the evidence", "species not in the evidence": "The evidence never mentions a {}", "does not name the answer": "It does not name the answer, {}", "states doubt as fact": "It states a doubt as a fact", "claims too much": "It claims too much with the word \"{}\"", "reason not in the evidence": "It gives a reason that is not in the evidence", "hides that sound and photo disagree": "It hides that the sound and the photo disagree", "urges a visit the evidence does not": "It urges a visit the evidence does not call for", "wrong scale": "It uses the wrong scale, {}", "length": "It is too short or too long"}


@app.post("/api/check")
def check_note(case: int = Body(...), note: str = Body(...)):
    """What the evidence does not support in a note about one of the stored cases. An empty list means it may be shown."""
    C = json.loads((OUT / "adaption_cases.json").read_text())
    if not 0 <= case < len(C): raise HTTPException(404, "No such case")
    return [PLAIN.get(k, k).format(v.strip()) for k, _, v in (x.partition(":") for x in note_check(note[:2000], C[case]["evidence"]))]


@app.get("/favicon.ico")
def icon(): return FileResponse(ROOT / "web/icon.svg", media_type="image/svg+xml")


def main():
    import uvicorn; uvicorn.run(app, host="127.0.0.1", port=8791, log_level="warning")


if __name__ == "__main__": main()
