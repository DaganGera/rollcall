"""Runs the sound model over data/raw/more and keeps, per recording, what the live system uses. Two halves at once: hear_more.py 0 2 and 1 2."""
import json, sys; from pathlib import Path
R = Path(__file__).parents[1]; sys.path.insert(0, str(R)); import numpy as np
from rollcall import sound as snd; from rollcall.predict import brain, jury, sound_evidence, pool_sound, K, KNOWN
from rollcall.species import SPECIES
k, n = map(int, sys.argv[1:3]); D = R / "data/raw/more"; L = json.loads((D / "more.json").read_text())[k::n]; B = brain("sound"); own = np.load(R / "data/raw/sound_emb.npz")["own_idx"]; out = dict(emb=[], cells=[], own=[], src=[]); ans = []
for q, r in enumerate(L):
    x, _ = snd.read(D / r["file"])
    if x is None: continue
    st, w = snd.windows(x); st, w = (st, w) if len(w) <= 12 else (st[:12], w[:12]); p = snd.perch(w); C = ((p["cells"].reshape(len(w), 64, -1) - B["pmean"]) @ B["pcomp"].T).astype(np.float32); E = sound_evidence(p["emb"], C, p["logits"][:, B["perch_idx"]] * B["perch_ok"], B); j = jury(x, st, E["animal"]); o = pool_sound({a: v[j] for a, v in E.items()}); s = o["outcome"][:K] if o["found"] else None; ans.append(dict(code=r["code"], file=r["file"], role=r["role"], by=r["by"], captive=r["captive"], found=o["found"], guess=KNOWN[int(s.argmax())] if s is not None else None, strange=round(float(o["outcome"][K]), 3) if s is not None else None))
    for i in j: out["emb"].append(p["emb"][i].astype(np.float16)); out["cells"].append(C[i].astype(np.float16)); out["own"].append(np.where(own >= 0, p["logits"][i][own], 0).astype(np.float32)); out["src"].append(r["file"])
    print(q, r["code"], ans[-1]["guess"], ans[-1]["strange"], flush=True)
np.savez(D / f"heard_{k}.npz", **{a: np.array(v) for a, v in out.items()}, ans=json.dumps(ans)); print("done")
