"""Real survey effort across the Nilgiris: species recorded per 0.05-degree cell, and the number expected if every cell had been searched equally hard.

Counts come from GBIF (birds, mammals, amphibians). The correction is rarefaction: the expected number of species in a random draw of the same number of records."""
import json, time; from concurrent.futures import ThreadPoolExecutor; from pathlib import Path
import numpy as np, requests
from scipy.special import gammaln
S = requests.Session(); S.headers["User-Agent"] = "biodiversity-research-fetch/1.0"; ROOT = Path(__file__).parents[1]; D = .05; LAT = np.arange(11.15, 11.70, D); LON = np.arange(76.35, 77.05, D); DRAW = 200
def cell(a):
    la, lo = a
    for k in range(6):
        try:
            r = S.get("https://api.gbif.org/v1/occurrence/search", params=[("decimalLatitude", f"{la:.3f},{la + D:.3f}"), ("decimalLongitude", f"{lo:.3f},{lo + D:.3f}"), ("classKey", 212), ("classKey", 359), ("classKey", 131), ("facet", "speciesKey"), ("facetLimit", 1500), ("facet", "year"), ("year.facetLimit", 60), ("limit", 0)], timeout=60)
            if r.status_code == 200:
                j = r.json(); f = {x["field"]: {c["name"]: c["count"] for c in x["counts"]} for x in j["facets"]}; return dict(lat=round(la, 3), lon=round(lo, 3), records=j["count"], species=f.get("SPECIES_KEY", {}), years=f.get("YEAR", {}))
        except requests.RequestException: pass
        time.sleep(2 + 2 * k)
    return None
def rarefy(c, n):
    c = np.array(list(c), float); N = c.sum()
    if N < n: return None
    lc = lambda a, b: gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1); p = np.where(N - c >= n, np.exp(lc(np.maximum(N - c, n), n) - lc(N, n)), 0); return float((1 - p).sum())
if __name__ == "__main__":
    with ThreadPoolExecutor(4) as ex: C = [c for c in ex.map(cell, [(a, b) for a in LAT for b in LON]) if c]
    yr = {}
    for c in C:
        for y, n in c["years"].items(): yr[y] = yr.get(y, 0) + n
    out = [dict(lat=c["lat"], lon=c["lon"], records=c["records"], seen=len(c["species"]), expected=None if (r := rarefy(c["species"].values(), DRAW)) is None else round(r, 1)) for c in C]; ok = [c for c in out if c["expected"]]; a, b = np.array([[c["seen"], c["records"]] for c in ok], float).T; e = np.array([c["expected"] for c in ok])
    from scipy.stats import spearmanr
    o = dict(cell=D, draw=DRAW, cells=out, years={y: yr[y] for y in sorted(yr) if y >= "2005"}, link_seen_effort=round(float(spearmanr(a, b)[0]), 2), link_expected_effort=round(float(spearmanr(e, b)[0]), 2), unsearched=sum(c["expected"] is None for c in out)); (ROOT / "outputs/nilgiris.json").write_text(json.dumps(o)); print({k: v for k, v in o.items() if k != "cells"}, len(out), "cells"); print(sorted(ok, key=lambda c: -c["seen"])[:4], sorted(ok, key=lambda c: -c["expected"])[:4])
