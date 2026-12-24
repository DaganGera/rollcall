"""Assemble the test-bench samples from held-out files only: the first file of each listed species, not a hand-picked best."""
import json, shutil, sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))
import numpy as np
from rollcall import sound as snd, stress
import soundfile as sf
ROOT = Path(__file__).parents[1]; S, I, O = ROOT / "data/samples/sound", ROOT / "data/samples/image", ROOT / "web/samples"; O.mkdir(exist_ok=True)
def f(kind, code, n=0): d = sorted(((S if kind == "sound" else I) / code).glob("*")); return d[min(n, len(d) - 1)] if d else None
L = [("koel", "Asian koel, sound and photo", "asian_koel", "asian_koel", dict(elevation=600, hour=6, habitat="garden")), ("junglefowl", "Grey junglefowl, sound and photo", "grey_junglefowl", "grey_junglefowl", dict(elevation=1500, hour=6, habitat="forest")), ("gaur", "Gaur, photo", None, "gaur", dict(elevation=1800, hour=17, habitat="grassland")), ("hornbill", "Stranger: great hornbill", "great_hornbill", "great_hornbill", dict(elevation=900, hour=9, habitat="forest")), ("pitta", "Stranger: Indian pitta", "indian_pitta", "indian_pitta", dict(elevation=700, hour=7, habitat="forest")), ("dhole", "Stranger: dhole, photo", None, "dhole", dict(elevation=1100, hour=8, habitat="forest")), ("tahr", "Stranger: Nilgiri tahr, photo", None, "nilgiri_tahr", dict(elevation=2200, hour=10, habitat="grassland")), ("hidden", "Stranger hiding under a barbet", "MIX", None, {}), ("clash", "Sound and photo that disagree", "indian_peafowl", "leopard", dict(elevation=900, hour=18, habitat="forest")), ("lost", "Chital at 2,300 metres", None, "chital", dict(elevation=2300, hour=2, habitat="shola")), ("rain", "Rain only", "noise", None, {}), ("empty", "Empty trail camera", None, "empty", {})]
out = []
for id_, label, s, i, ctx in L:
    r = dict(id=id_, label=label, **ctx)
    if s == "MIX": a, b = (snd.windows(snd.read(f("sound", c))[0], 1)[1][0] for c in ("white_cheeked_barbet", "indian_pitta")); (O / "hidden.wav").write_bytes(stress.wav(snd.norm(a / a.std() + 1.0 * b / b.std()))); r["sound"] = "hidden.wav"
    elif s: p = (S / "noise/rain.wav") if s == "noise" else f("sound", s); shutil.copy(p, O / f"{id_}{p.suffix}"); r["sound"] = f"{id_}{p.suffix}"
    if i:
        p = f("image", i)
        if p: shutil.copy(p, O / f"{id_}{p.suffix}"); r["image"] = f"{id_}{p.suffix}"
    if "sound" in r or "image" in r: out.append(r)
(O / "samples.json").write_text(json.dumps(out, indent=1)); print(len(out), "samples")
