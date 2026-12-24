"""Read the Ghost Population tables, repair them, and record every repair that was made."""
from pathlib import Path
import numpy as np, pandas as pd

WAVES = ["W0", "W1", "W2", "W3"]
HABITAT = ["canopy_fraction", "fragmentation", "disturbance_index", "water_availability"]
WEATHER = ["noise_index", "obstruction_index", "rain_index"]
BLANK = {"", "NA", "N/A", "NULL", "NAN", "NONE"}


def _num(col, lo=None, hi=None, log=None, name=""):
    """Text to number: understands '19.93%', blanks out sentinels such as -0.25, 1.27 and -1."""
    text = col.where(~col.str.upper().isin(BLANK))
    pct = text.str.endswith("%", na=False)
    v = pd.to_numeric(text.str.rstrip("%"), errors="coerce").astype(float)
    v = v.where(~pct, v / 100)
    bad = pd.Series(False, index=col.index)
    if lo is not None:
        bad = v.notna() & ~v.between(lo, hi)
        v = v.mask(bad)
    if log is not None:
        log[f"{name}: blank"] = int(text.isna().sum())
        if pct.any(): log[f"{name}: percent text converted"] = int(pct.sum())
        if bad.any(): log[f"{name}: impossible value removed"] = int(bad.sum())
    return v


def load(folder):
    folder, log = Path(folder), {}
    raw = {}
    for f in ["surveys", "species", "sites", "habitat_by_wave", "detector_outputs", "reference_occupancy"]:
        p = folder / f"{f}.csv"
        if not p.exists():
            if f in ("reference_occupancy", "habitat_by_wave"):
                raw[f] = None; log[f"{f}: file missing"] = 1; continue
            raise FileNotFoundError(f"{p} is required")
        t = pd.read_csv(p, dtype=str, keep_default_na=False)
        t.columns = [str(c).strip().lower().replace(" ", "_") for c in t.columns]; before = t.copy()
        t = t.apply(lambda c: c.str.strip())
        for c in ("site_id", "survey_id", "species_id", "region", "wave", "firmware"):
            if c in t: t[c] = t[c].str.upper()
        for c in ("modality", "time_of_day", "guild", "reported_detection"):
            if c in t: t[c] = t[c].str.lower()
        log[f"{f}: rows with untidy text"] = int((before != t).any(axis=1).sum())
        n = len(t); t = t.drop_duplicates().reset_index(drop=True); log[f"{f}: duplicate rows dropped"] = n - len(t)
        raw[f] = t
    s, sp, si, h, d, g = (raw[k] for k in ["surveys", "species", "sites", "habitat_by_wave", "detector_outputs", "reference_occupancy"])

    for c in ["elevation_m", "initial_canopy", "initial_isolation", "audit_cost"]: si[c] = _num(si[c])
    for c in ["audio_suitability", "camera_suitability", "conservation_weight"]: sp[c] = _num(sp[c])
    si = si.sort_values("site_id").reset_index(drop=True); sp = sp.sort_values("species_id").reset_index(drop=True)

    s["scheduled"] = _num(s.scheduled_minutes, 1, 1e5, log, "scheduled_minutes")
    s["active"] = _num(s.active_minutes, 0, 1e5, log, "active_minutes")
    over = s.active > s.scheduled; log["active_minutes: longer than scheduled, removed"] = int(over.sum()); s.loc[over, "active"] = np.nan
    for c in WEATHER: s[c] = _num(s[c], 0, 1, log, c)
    s["effort"] = s.active / s.scheduled
    s["effort_known"] = s.effort.notna()
    for c in ["effort"] + WEATHER:
        src = s[c].where(s.effort != 0) if c == "effort" else s[c]
        s[c] = s[c].fillna(src.groupby([s.modality, s.wave]).transform("median")).fillna(src.median()).fillna(.5)
    n = len(s); s = s.drop_duplicates("survey_id").reset_index(drop=True); log["surveys: conflicting repeats dropped"] = n - len(s)
    log["surveys: sensor recorded nothing (0 active minutes)"] = int((s.effort == 0).sum())

    d["score"] = _num(d.model_score, 0, 1, log, "model_score")
    d["events"] = _num(d.event_count, 0, 1e6, log, "event_count")
    d["y"] = d.reported_detection.map({"0": 0., "1": 1., "false": 0., "true": 1.})
    log["reported_detection: blank"] = int(d.y.isna().sum())
    known = d.y.notna() & d.score.notna()
    cut = (d.score[known & (d.y == 1)].min() + d.score[known & (d.y == 0)].max()) / 2 if known.any() else .55
    fix = d.y.isna() & d.score.notna(); d.loc[fix, "y"] = (d.score[fix] > cut).astype(float)
    fix2 = d.y.isna() & d.events.notna(); d.loc[fix2, "y"] = (d.events[fix2] > 0).astype(float)
    log["reported_detection: recovered from score or count"] = int(fix.sum() + fix2.sum())
    n = len(d); d = d.drop_duplicates(["survey_id", "species_id", "y", "score", "events"]).sort_values("y", na_position="last")
    d = d.drop_duplicates(["survey_id", "species_id"]).reset_index(drop=True); log["detector_outputs: repeats dropped after cleaning"] = n - len(d)
    orphan = ~d.survey_id.isin(s.survey_id) | ~d.species_id.isin(sp.species_id); log["detector_outputs: no matching survey or species"] = int(orphan.sum())
    d = d[~orphan]
    bad = ~s.site_id.isin(si.site_id) | ~s.wave.isin(WAVES); log["surveys: unknown site or wave"] = int(bad.sum()); s = s[~bad].reset_index(drop=True)

    grid = pd.MultiIndex.from_product([si.site_id, sp.species_id, WAVES], names=["site_id", "species_id", "wave"]).to_frame(index=False)
    if h is not None:
        for c in HABITAT: h[c] = _num(h[c], 0, 1, log, c)
        h = h.drop_duplicates(["site_id", "wave"]); grid = grid.merge(h[["site_id", "wave"] + HABITAT], how="left")
    else:
        for c in HABITAT: grid[c] = np.nan
    for c in HABITAT: grid[c] = grid[c].fillna(grid.groupby("site_id")[c].transform("mean")).fillna(grid[c].median()).fillna(.5)
    grid = grid.merge(si, on="site_id").merge(sp, on="species_id")
    for c in ["elevation_m", "initial_isolation"]: grid[c] = grid[c].fillna(grid[c].median())
    grid["z"] = np.nan
    if g is not None and len(g):
        key = g.site_id + "|" + g.species_id + "|" + g.wave
        val = pd.to_numeric(g.occupied, errors="coerce"); grid["z"] = (grid.site_id + "|" + grid.species_id + "|" + grid.wave).map(dict(zip(key, val)))
    m = d.merge(s, on="survey_id").merge(sp, on="species_id")
    raw_any = m.y.fillna(0).groupby([m.site_id, m.species_id, m.wave]).max()
    grid["raw"] = pd.MultiIndex.from_frame(grid[["site_id", "species_id", "wave"]]).map(raw_any.to_dict()).to_numpy(dtype=float)
    grid["raw"] = grid.raw.fillna(0)
    pos = dict(zip(grid.site_id + "|" + grid.species_id + "|" + grid.wave, range(len(grid))))
    m["cell"] = (m.site_id + "|" + m.species_id + "|" + m.wave).map(pos).astype(int); heard = m.y.notna() & (m.effort > 0)
    return dict(surveys=s, species=sp, sites=si, grid=grid, looks=m[heard].reset_index(drop=True), silent=m[~heard & (m.effort > 0)].reset_index(drop=True), log=log)
