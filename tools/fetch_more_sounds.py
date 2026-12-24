"""More openly licensed recordings of the species with the fewest: iNaturalist, any place, wild or captive, Creative Commons only. Writes data/raw/more/."""
import collections, csv, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
R = Path(__file__).parents[1]; sys.path.insert(0, str(R)); from rollcall.species import INFO
D = R / "data/raw/more"; D.mkdir(parents=True, exist_ok=True); S = requests.Session(); S.headers["User-Agent"] = "biodiversity-research-fetch/1.0"; M = list(csv.DictReader(open(R / "data/raw/sound_manifest.csv"))); n = collections.Counter(r["code"] for r in M); had = {r["url"].split("/")[-1].split("?")[0] for r in M}; out = []
for c, i in INFO.items():
    if n[c] >= 45: continue
    k = 0
    for sci in [i["sci"]] + {"nilgiri_langur": ["Trachypithecus johnii"], "nilgiri_tahr": ["Hemitragus hylocrius"], "wild_boar": ["Sus scrofa"]}.get(c, []):
        try: L = S.get("https://api.inaturalist.org/v1/observations", params=dict(taxon_name=sci, sounds="true", per_page=60, sound_license="cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nc-sa,cc-by-nd,cc-by-nc-nd"), timeout=30).json()["results"]
        except Exception as e: print(c, repr(e)[:80]); continue
        for o in L:
            if o.get("quality_grade") == "needs_id" and (o.get("num_identification_agreements") or 0) < 1: continue
            if not (o.get("taxon") or {}).get("name", "").startswith(sci): continue
            for s in o["sounds"][:1]:
                f = (s.get("file_url") or "").split("?")[0].split("/")[-1]
                if f and f not in had and s.get("license_code"): had.add(f); k += 1; out.append(dict(code=c, file=f"{c}__{f}", url=s["file_url"], licence=s["license_code"], by=str(o["user"]["login"]), captive=o.get("captive"), grade=o["quality_grade"], id=o["id"], role=i["role"]))
        time.sleep(.8)
    print(f"{c:28s} had {n[c]:3d}  new {k}", flush=True)
def get(r):
    f = D / r["file"]
    for _ in range(4):
        if f.exists(): return True
        try: q = S.get(r["url"], timeout=40); q.raise_for_status(); f.write_bytes(q.content)
        except Exception: time.sleep(1)
    return f.exists()
with ThreadPoolExecutor(6) as ex: ok = list(ex.map(get, out))
out = [r for r, k in zip(out, ok) if k]; (D / "more.json").write_text(json.dumps(out, indent=0)); print("saved", len(out), "recordists", len({r["by"] for r in out}))
