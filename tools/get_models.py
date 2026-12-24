"""Download the encoders once; everything after that runs offline. Checksums are verified."""
import hashlib, sys; from pathlib import Path
import requests
M = Path(__file__).parents[1] / "models"
FILES = {"perch_v2.onnx": ("https://huggingface.co/justinchuby/Perch-onnx/resolve/main/perch_v2_no_dft.onnx", "4dcf71c18a147198545944bb5149697e89e3ad2e16637fa8f0edf6d13035a017"),
         "birdnet_v3.onnx": ("https://zenodo.org/records/24362980/files/BirdNET+_V3.0_Global_12K_FP32.onnx?download=1", "1486452fd754cbddca267f1ef6f15bd244178f117fd1461a4fbc0b14a8dca223"),
         "megadetector_v6.onnx": ("https://zenodo.org/records/15398270/files/MDV6-yolov9-c.onnx?download=1", "ef9d9e8cc767d7bc987c529e7596604f67ef577c3f6f0af8ecd97d23afa90355"),
         "things_dfine_s.onnx": ("https://huggingface.co/onnx-community/dfine_s_obj365-ONNX/resolve/main/onnx/model.onnx", "372feaa33ac6ba67d7df8589628f6abc395b3c6981c4edc70dfcfe2949751120"),
         "bioclip2_night_int8.onnx": ("https://github.com/DaganGera/rollcall/releases/download/models-v1/bioclip2_night_int8.onnx", "56a00b06953788f7ba22b3e93d105478cf56de98c51deeadb039ad73f4c2cda6"),
         "bioclip2_text_int8.onnx": ("https://github.com/DaganGera/rollcall/releases/download/models-v1/bioclip2_text_int8.onnx", "38a357bd858a1bf3b95ae75669f81ceefb0e9580f82cf8280375137d31572e64"),
         "all_names.npz": ("https://github.com/DaganGera/rollcall/releases/download/models-v1/all_names.npz", "b0216c82cb75b4f9bdba8698bfc4d6e9faf5da612215eef92e8b4d804d1956e4")}
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22): h.update(b)
    return h.hexdigest()
bad = 0
for n, (u, want) in FILES.items():
    p = M / n
    if p.exists() and sha(p) == want: print("ok      ", n); continue
    print("fetching", n); t = p.with_suffix(".part")
    with requests.get(u, stream=True, timeout=60) as r:
        if r.status_code != 200: print(f"could not fetch {n} (HTTP {r.status_code}). If the repository is private, run: gh release download models-v1 -D models --clobber"); bad = 1; continue
        with open(t, "wb") as f: [f.write(b) for b in r.iter_content(1 << 20)]
    if sha(t) != want: t.unlink(); print("checksum mismatch", n); bad = 1
    else: t.rename(p)
sys.exit(bad)
