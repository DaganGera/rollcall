"""Download the three frozen encoders once; everything after that runs offline. Checksums are verified."""
import hashlib, sys; from pathlib import Path
import requests
M = Path(__file__).parents[1] / "models"
FILES = {"perch_v2.onnx": ("https://huggingface.co/justinchuby/Perch-onnx/resolve/main/perch_v2_no_dft.onnx", "4dcf71c18a147198545944bb5149697e89e3ad2e16637fa8f0edf6d13035a017"),
         "megadetector_v6.onnx": ("https://zenodo.org/records/15398270/files/MDV6-yolov9-c.onnx?download=1", "ef9d9e8cc767d7bc987c529e7596604f67ef577c3f6f0af8ecd97d23afa90355"),
         "bioclip2_int8.onnx": (None, "da9789b607c2385d31861dc427fa85ac0b150dc6a8273e4bf37ab8d846ac4cdf")}
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22): h.update(b)
    return h.hexdigest()
bad = 0
for n, (u, want) in FILES.items():
    p = M / n
    if p.exists() and sha(p) == want: print("ok      ", n); continue
    if not u: print("missing ", n, "- attached to this repository's release, or rebuilt by kaggle/image (a rebuilt file may have a different checksum)"); bad = 1; continue
    print("fetching", n); t = p.with_suffix(".part")
    with requests.get(u, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(t, "wb") as f: [f.write(b) for b in r.iter_content(1 << 20)]
    if sha(t) != want: t.unlink(); print("checksum mismatch", n); bad = 1
    else: t.rename(p)
sys.exit(bad)
