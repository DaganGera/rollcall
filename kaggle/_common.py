import csv, hashlib, io, json, os, random, re, subprocess, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, requests
T0 = time.time(); OUT = Path("/kaggle/working"); TMP = Path("/tmp/media"); TMP.mkdir(exist_ok=True, parents=True)
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
def split_of(who):  # recorder-disjoint split, fixed before any training
    v = int(hashlib.md5(("rollcall" + str(who)).encode()).hexdigest(), 16) % 100
    return "train" if v < 60 else "cal" if v < 80 else "test"
S = requests.Session(); S.headers["User-Agent"] = "biodiversity-research-fetch/1.0"
S.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=48))
def api(url, **p):
    for k in range(7):
        try:
            r = S.get(url, params=p, timeout=40)
            if r.status_code == 200: return r.json()
        except requests.RequestException: pass
        time.sleep(1.5 * 2 ** k * random.uniform(.7, 1.3))
    return {"results": [], "facets": []}
def listing(kind, cap):
    MT = {"image": "StillImage", "sound": "Sound"}[kind]
    def rows(sp):
        key = api("https://api.gbif.org/v1/species/match", name=sp["sci"]).get("usageKey"); out, seen = [], set()
        for country in ("IN", None):
            for off in ((0, 300) if country else (0,)):
                p = dict(taxonKey=key, mediaType=MT, limit=300, offset=off)
                if country: p["country"] = country
                for o in api("https://api.gbif.org/v1/occurrence/search", **p)["results"]:
                    for m in o.get("media", []):
                        u = m.get("identifier") or ""; lic = m.get("license") or o.get("license") or ""
                        if m.get("type") != MT or u in seen or not u.startswith("http") or ("creativecommons" not in lic and "CC" not in lic): continue
                        if kind == "image" and "inaturalist-open-data" not in u: continue
                        seen.add(u); out.append(dict(code=sp["code"], role=sp["role"], group=sp["group"], url=u, licence=lic, by=o.get("recordedBy", "") or m.get("rightsHolder", "") or str(o["key"]),
                            lat=o.get("decimalLatitude"), lon=o.get("decimalLongitude"), elev=o.get("elevation"), when=o.get("eventDate", ""), country=o.get("countryCode", ""), gbif=o["key"])); break
            if len(out) >= cap: break
        random.Random(0).shuffle(out); per, keep, ids = {}, [], set()
        for lim in (4, 12, 999):
            for i, r in enumerate(out):
                if i not in ids and per.get(r["by"], 0) < lim and len(keep) < cap: ids.add(i); keep.append(r); per[r["by"]] = per.get(r["by"], 0) + 1
        for r in keep: r["split"] = split_of(r["by"]) if r["role"] == "known" else "stranger"
        return keep
    allr = []
    with ThreadPoolExecutor(4) as ex:
        for sp, r in zip(SPECIES, ex.map(rows, SPECIES)): log(sp["code"], len(r)); allr += r
    return allr
def fetch(r, kind):
    u = r["url"].replace("/original.", "/medium.") if kind == "image" else r["url"]
    f = TMP / f"{kind}_{r['gbif']}"; r["path"] = str(f)
    for k in range(3):
        try:
            q = S.get(u, timeout=60)
            if q.status_code == 200 and len(q.content) > 2000: f.write_bytes(q.content); return r
            if q.status_code in (403, 404): return None
        except requests.RequestException: pass
        time.sleep(3 * (k + 1))
def save_manifest(rows, name):
    with open(OUT / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, [k for k in rows[0] if k != "path"], extrasaction="ignore"); w.writeheader(); w.writerows(rows)
