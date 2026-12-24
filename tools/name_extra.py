"""Common names for the insects, spiders, plants and fungi in data/raw/extra/names.json, from iNaturalist (about one request a second)."""
import json, time
from pathlib import Path
import requests
D = Path(__file__).parents[1] / "data/raw/extra"; N = list(json.loads((D / "names.json").read_text())); S = requests.Session(); S.headers["User-Agent"] = "biodiversity-research-fetch/1.0"; F = D / "common.json"; C = json.loads(F.read_text()) if F.exists() else {}
for i, n in enumerate(n for n in N if n not in C):
    try:
        r = S.get("https://api.inaturalist.org/v1/taxa", params=dict(q=n, rank="species", per_page=3), timeout=20)
        if r.status_code == 429: time.sleep(20); continue
        C[n] = next((x.get("preferred_common_name", "") for x in r.json().get("results", []) if x["name"] == n), "")
    except Exception: pass
    if i % 50 == 0: F.write_text(json.dumps(C)); print(i, len(N), flush=True)
    time.sleep(.6)
F.write_text(json.dumps(C)); print("done", len(C), sum(map(bool, C.values())))
