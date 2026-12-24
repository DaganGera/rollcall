"""Do real files through the real predictor score like the cached evaluation? Usage: check_live.py part parts [sound|image]"""
import sys, json; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))
from rollcall.predict import predict, KNOWN
from rollcall.species import INFO
ROOT = Path(__file__).parents[1]; i, n = int(sys.argv[1]), int(sys.argv[2]); out = []
for kind in sys.argv[3:] or ("image", "sound"):
    for p in sorted((ROOT / "data/samples" / kind).glob("*/*"))[i::n]:
        o = predict(**{kind: p}); k = [c["code"] for c in o["candidates"] if c.get("code") in KNOWN]; c = p.parent.name; out.append(dict(kind=kind, code=c, role=INFO[c]["role"] if c in INFO else c, status=o["status"], top=bool(k) and k[0] == c, named_wrong=o["status"] == "known" and o["species"] != c))
(ROOT / f"data/live_{i}.json").write_text(json.dumps(out)); print(len(out))
