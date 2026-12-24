"""Living things outside the taught groups (insects, spiders, reptiles, plants, fungi): a photo list for testing, and the names of the ones recorded most in India.
Writes data/raw/extra/photos.json and names.json. Names and links only, no photos."""
import collections, json, random, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
D = Path(__file__).parents[1] / "data/raw/extra"; D.mkdir(parents=True, exist_ok=True); S = requests.Session(); S.headers["User-Agent"] = "biodiversity-research-fetch/1.0"; A = "https://api.gbif.org/v1/occurrence/search"; HILLS = dict(decimalLatitude="11,11.8", decimalLongitude="76,77.2")
def get(**q):
    for k in range(5):
        try: r = S.get(A, params=q, timeout=40); r.raise_for_status(); return r.json()
        except Exception: time.sleep(1 + 2 * k)
    return {}
GROUPS = dict(insect=(216, 420), spider=(367, 130), reptile=(11592253, 260), plant=(6, 480), fungus=(5, 110))
def page(a): g, key, off, year = a; return g, get(country="IN", taxonKey=key, mediaType="StillImage", limit=300, offset=off, year=year).get("results", [])
jobs = [(g, k, off, y) for g, (k, n) in GROUPS.items() for y in (2019, 2021, 2023, 2024) for off in (0, 1500)]
with ThreadPoolExecutor(8) as ex: P = list(ex.map(page, jobs))
out, per = [], collections.Counter()
for g, L in P:
    for o in L:
        s = o.get("species") or ""
        for m in o.get("media", [])[:1]:
            u, lic = m.get("identifier") or "", m.get("license") or ""
            if s and "inaturalist-open-data" in u and "creativecommons" in lic and per[s] < 6: per[s] += 1; out.append(dict(id="x" + str(o["key"]), kind=g, main=s, role="extra", by=o.get("recordedBy") or "", split="", url=u.replace("/original.", "/medium.")))
random.Random(3).shuffle(out); keep = [x for g, (_, n) in GROUPS.items() for x in [y for y in out if y["kind"] == g][:n]]; (D / "photos.json").write_text(json.dumps(keep)); print("photos", collections.Counter(x["kind"] for x in keep), flush=True)
def facet(a): g, k, n, q = a; return g, [(c["name"], c["count"]) for f in get(country="IN", taxonKey=k, facet="scientificName", facetLimit=n, limit=0, **q).get("facets", []) for c in f["counts"]]
names = {}
with ThreadPoolExecutor(6) as ex:
    for g, L in ex.map(facet, [("insect", 216, 900, HILLS), ("insect", 216, 900, {}), ("spider", 367, 250, {}), ("plant", 6, 900, HILLS), ("plant", 6, 900, {}), ("fungus", 5, 150, {})]):
        for n, c in L:
            q = n.split()
            if len(q) > 1 and q[1].isalpha() and q[1].islower(): names.setdefault(" ".join(q[:2]), g)
(D / "names.json").write_text(json.dumps(names)); print("names", collections.Counter(names.values()))
