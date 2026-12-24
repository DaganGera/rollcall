"""Collect openly licensed photos and recordings through GBIF, keeping licence, recorder and place for every file.

Resumable: files already on disk are skipped. Usage: fetch_media.py image|sound
"""
import csv, json, random, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from species_list import SPECIES
KIND = sys.argv[1]; CAP = {"image": 150, "sound": 90}[KIND]; ROOT = Path(__file__).parents[1] / "data/media" / KIND
MT = {"image": "StillImage", "sound": "Sound"}[KIND]; S = requests.Session(); S.headers["User-Agent"] = "biodiversity-research-fetch/1.0"
def api(url, **p):
    for k in range(7):
        try:
            r = S.get(url, params=p, timeout=40)
            if r.status_code == 200: return r.json()
        except requests.RequestException: pass
        time.sleep(1.5 * 2 ** k * random.uniform(.7, 1.3))
    return {"results": []}
def rows(sp):
    key = api("https://api.gbif.org/v1/species/match", name=sp["sci"]).get("usageKey"); out, seen = [], set()
    for country in ("IN", None):
        for off in (0, 300) if country else (0,):
            p = dict(taxonKey=key, mediaType=MT, limit=300, offset=off)
            if country: p["country"] = country
            for o in api("https://api.gbif.org/v1/occurrence/search", **p)["results"]:
                for m in o.get("media", []):
                    u = m.get("identifier") or ""; lic = m.get("license") or o.get("license") or ""
                    if m.get("type") != MT or u in seen or not u.startswith("http") or "creativecommons" not in lic and "CC" not in lic: continue
                    if KIND == "image" and "inaturalist-open-data" not in u: continue
                    seen.add(u); out.append(dict(code=sp["code"], url=u, licence=lic, by=o.get("recordedBy", "") or m.get("rightsHolder", ""), lat=o.get("decimalLatitude"), lon=o.get("decimalLongitude"),
                        elev=o.get("elevation"), when=o.get("eventDate", ""), time=o.get("eventTime", ""), country=o.get("countryCode", ""), gbif=o["key"])); break
        if len(out) >= CAP: break
    random.Random(0).shuffle(out); per, keep = {}, []
    for lim in (4, 12, 999):                       # spread across recorders first
        for r in out:
            if r not in keep and per.get(r["by"], 0) < lim and len(keep) < CAP: keep.append(r); per[r["by"]] = per.get(r["by"], 0) + 1
    return keep
def get(r):
    u = r["url"]; u = u.replace("/original.", "/medium.") if KIND == "image" else u
    ext = (re.search(r"\.(jpe?g|png|mp3|wav|m4a|ogg)", u.lower()) or [".jpg" if KIND == "image" else ".mp3"])[0]
    f = ROOT / r["code"] / f"{r['gbif']}{ext}"; r["file"] = str(f.relative_to(ROOT))
    if f.exists() and f.stat().st_size > 2000: return r
    f.parent.mkdir(parents=True, exist_ok=True)
    for k in range(3):
        try:
            q = S.get(u, timeout=60, stream=True)
            if q.status_code == 200:
                b = b""
                for c in q.iter_content(65536):
                    b += c
                    if len(b) > 6_000_000: break
                if len(b) > 6_000_000 and ext != ".mp3": return None
                if len(b) > 2000: f.write_bytes(b); return r
                return None
            if q.status_code in (403, 404): return None
        except requests.RequestException: pass
        time.sleep(3 * (k + 1))
    return None
ROOT.mkdir(parents=True, exist_ok=True); allr = []
with ThreadPoolExecutor(3) as ex:
    for sp, r in zip(SPECIES, ex.map(rows, SPECIES)): print(sp["code"], len(r), flush=True); allr += r
random.Random(1).shuffle(allr); t = time.time()
with ThreadPoolExecutor(24 if KIND == "image" else 6) as ex: done = [r for r in ex.map(get, allr) if r]
with open(ROOT.parent.parent / f"manifest_{KIND}.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(done[0])); w.writeheader(); w.writerows(done)
print("saved", len(done), "of", len(allr), round(time.time() - t), "s")
