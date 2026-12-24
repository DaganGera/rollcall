"""Assemble the test-bench samples from held-out files only: the first file of each listed species whose licence allows trimming and mixing, not a hand-picked best."""
import csv, json, shutil, sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))
import numpy as np
from rollcall import sound as snd, stress
import soundfile as sf
ROOT = Path(__file__).parents[1]; S, I, O = ROOT / "data/samples/sound", ROOT / "data/samples/image", ROOT / "web/samples"; O.mkdir(exist_ok=True)
CREDIT = {(k, r["gbif"]): r for k in ("sound", "image") for r in csv.DictReader(open(ROOT / f"data/raw/{k}_manifest.csv"))}
def credit(kind, p):
    r = CREDIT.get((kind, p.stem))
    if not r: return ("ESC-50 dataset, K. J. Piczak", "CC BY-NC 3.0", "https://github.com/karolpiczak/ESC-50") if kind == "sound" else ("Caltech Camera Traps, LILA BC", "CDLA-Permissive", "https://lila.science/datasets/caltech-camera-traps")
    m = r["licence"].rstrip("/").split("/"); return (r["by"], "CC0" if "zero" in m else f"CC {m[-2].upper()} {m[-1]}", f"https://www.gbif.org/occurrence/{r['gbif']}") if "creativecommons" in r["licence"] else ("Caltech Camera Traps, LILA BC", "CDLA-Permissive", "https://lila.science/datasets/caltech-camera-traps")
def f(kind, code, n=0): ok = [p for p in sorted(((S if kind == "sound" else I) / code).glob("*")) if "-nd" not in CREDIT.get((kind, p.stem), {}).get("licence", "") and "/by-nd" not in CREDIT.get((kind, p.stem), {}).get("licence", "")]; return ok[min(n, len(ok) - 1)] if ok else None
L = [("koel", "Asian koel, sound and photo", "asian_koel", "asian_koel", dict(elevation=600, hour=6, habitat="garden")), ("junglefowl", "Grey junglefowl, sound and photo", "grey_junglefowl", "grey_junglefowl", dict(elevation=1500, hour=6, habitat="forest")), ("gaur", "Gaur, photo", None, "gaur", dict(elevation=1800, hour=17, habitat="grassland")), ("hornbill", "Stranger: great hornbill", "great_hornbill", "great_hornbill", dict(elevation=900, hour=9, habitat="forest")), ("hornbill2", "Another great hornbill", ("great_hornbill", 1), ("great_hornbill", 1), dict(elevation=1100, hour=16, habitat="forest")), ("pitta", "Stranger: Indian pitta", "indian_pitta", "indian_pitta", dict(elevation=700, hour=7, habitat="forest")), ("dhole", "Stranger: dhole, photo", None, "dhole", dict(elevation=1100, hour=8, habitat="forest")), ("tahr", "Stranger: Nilgiri tahr, photo", None, "nilgiri_tahr", dict(elevation=2200, hour=10, habitat="grassland")), ("hidden", "Stranger hiding under a barbet", "MIX", None, {}), ("clash", "Sound and photo that disagree", "indian_peafowl", "tiger", dict(elevation=900, hour=18, habitat="forest")), ("lost", "Chital at 2,300 metres", None, "chital", dict(elevation=2300, hour=2, habitat="shola")), ("rain", "Rain only", "noise", None, {}), ("empty", "Empty trail camera", None, "empty", {})]
out = []
for id_, label, s, i, ctx in L:
    r = dict(id=id_, label=label, **ctx); cr = []
    if s == "MIX": cr += [("Sound", *credit("sound", f("sound", c))) for c in ("white_cheeked_barbet", "indian_pitta")]; a, b = (snd.windows(snd.read(f("sound", c))[0], 1)[1][0] for c in ("white_cheeked_barbet", "indian_pitta")); (O / "hidden.wav").write_bytes(stress.wav(snd.norm(a / a.std() + 1.0 * b / b.std()))); r["sound"] = "hidden.wav"
    elif s:
        p = (S / "noise/rain.wav") if s == "noise" else (f("sound", *s) if isinstance(s, tuple) else f("sound", s))
        if not p: print("no usable licence:", s); continue
        cr.append(("Sound", *credit("sound", p))); shutil.copy(p, O / f"{id_}{p.suffix}"); r["sound"] = f"{id_}{p.suffix}"
    if i:
        p = f("image", *i) if isinstance(i, tuple) else f("image", i)
        if p: cr.append(("Photo", *credit("image", p))); shutil.copy(p, O / f"{id_}{p.suffix}"); r["image"] = f"{id_}{p.suffix}"
    if "sound" in r or "image" in r: out.append(r | dict(credits=cr))
(O / "samples.json").write_text(json.dumps(out, indent=1)); print(len(out), "samples")
(O / "CREDITS.md").write_text("# Sample credits\n\nRecordings are trimmed to 20 seconds and converted; `hidden.wav` is a mix of two recordings. Each file keeps its original licence.\n\n" + "\n".join(f"- {r['label']}: {k.lower()} by {b}, {l}, <{u}>" for r in out for k, b, l, u in r["credits"]) + "\n")
