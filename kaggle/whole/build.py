"""Packs the live code and the photo list into five private Kaggle scripts:  python kaggle/whole/build.py /some/temporary/folder"""
import base64, csv, io, json, os, sys, zipfile
from pathlib import Path
R = Path(__file__).parents[2]; T = Path(sys.argv[1]); N = 5; b = io.BytesIO()
with zipfile.ZipFile(b, "w", zipfile.ZIP_LZMA) as z:
    z.writestr("rollcall/__init__.py", "")
    for f in ("image", "sound", "things", "heads", "stress"): z.write(R / f"rollcall/{f}.py", f"rollcall/{f}.py")
    z.write(R / "models/things.json", "models/things.json"); s = io.StringIO(); w = csv.DictWriter(s, ["code", "role", "url", "gbif", "split"], extrasaction="ignore"); w.writeheader(); [w.writerow(r) for r in csv.DictReader(open(R / "data/raw/image_manifest.csv")) if r["split"] != "train" or r["role"] == "empty"]; z.writestr("photos.csv", s.getvalue()); z.write(R / "data/raw/coco/things.json", "coco.json"); z.write(R / "data/raw/extra/photos.json", "extra.json")
P = base64.b64encode(b.getvalue()).decode(); body = (Path(__file__).parent / "body.py").read_text(); print("pack", len(P) // 1024, "KB")
for k in range(N):
    d = T / f"whole{k}"; d.mkdir(parents=True, exist_ok=True); (d / "run.py").write_text(f"SHARD, SHARDS = {k}, {N}\nPACK = '{P}'\n" + body); (d / "kernel-metadata.json").write_text(json.dumps(dict(id=f"{os.environ.get("KAGGLE_USERNAME", "your-name")}/rollcall-whole-{k}", title=f"rollcall-whole-{k}", code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=False, enable_internet=True, dataset_sources=[], competition_sources=[], kernel_sources=[], model_sources=[])))
