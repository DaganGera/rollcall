"""Everyday sounds (ESC-50) through the live system, kept as numbers for tools/train_things.py: what the sound model says about things that are not wildlife."""
import json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).parents[1]; sys.path.insert(0, str(R)); from rollcall.predict import predict, perch_labels, hear
L = np.array(perch_labels()); thing = np.array([" " not in l for l in L]); P = json.loads((R / "data/raw/esc/pick.json").read_text()); P += [[str(f), "wild:" + f.parent.name] for f in sorted((R / "data/samples/sound").glob("*/*"))]; out = []; k, n = (int(v) for v in sys.argv[1:3]) if len(sys.argv) > 2 else (0, 1); P = P[k::n]
for f, c in P:
    s, n = hear(f)
    if s is None: continue
    g = s["logits"].max(0); i = np.argsort(np.where(thing, -g, 1e3))[:6]; out.append(dict(file=Path(f).name, kind=c, found=bool(s["found"]), animal=float(s["animal"]), top=float(g[~thing].max()), best=str(L[~thing][g[~thing].argmax()]), strange=float(s.get("strange", 0)), known=float(1 - s["outcome"][-1]) if s["found"] else 0., things=[[str(L[j]), float(g[j])] for j in i])); (R / f"data/raw/esc/heard_{k}.json").write_text(json.dumps(out))
print("done", len(out))
