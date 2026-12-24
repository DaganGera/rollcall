# Names: a text encoder that runs offline, embeddings for every species the sound model knows, and common names for them.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "open_clip_torch", "onnx", "onnxruntime", "onnxscript"], check=False)
import torch, open_clip
import torch.nn.functional as F
torch.set_num_threads(os.cpu_count()); model, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2"); model = model.eval().float(); tok = open_clip.get_tokenizer("hf-hub:imageomics/bioclip-2"); log("model", type(tok), getattr(tok, "context_length", None))
class T(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x): return F.normalize(s.m.encode_text(x), dim=-1)
try:
    ex = tok(["a photo of Panthera tigris.", "a photo of a tiger."]); torch.onnx.export(T(model).eval(), ex, "/tmp/t.onnx", input_names=["tokens"], output_names=["emb"], dynamic_axes={"tokens": {0: "n"}, "emb": {0: "n"}}, opset_version=17, dynamo=False)
    from onnxruntime.quantization import quantize_dynamic, QuantType; import onnxruntime as ort
    quantize_dynamic("/tmp/t.onnx", str(OUT / "bioclip2_text_int8.onnx"), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"], per_channel=True); q = ort.InferenceSession(str(OUT / "bioclip2_text_int8.onnx"))
    names = ["a photo of Panthera tigris.", "a photo of a coyote.", "a photo of Great Hornbill.", "a photo of black-and-white frog's egg."]; t = tok(names)
    with torch.no_grad(): a = T(model)(t).numpy()
    b = q.run(None, {"tokens": t.numpy()})[0]; log("text int8 cosine", (a * b).sum(1), "MB", os.path.getsize(OUT / "bioclip2_text_int8.onnx") / 1e6); (OUT / "token_check.json").write_text(json.dumps([[n, x.tolist()] for n, x in zip(names, t)]))
    import shutil; shutil.copy(Path(open_clip.__file__).parent / "bpe_simple_vocab_16e6.txt.gz", OUT / "bpe_simple_vocab_16e6.txt.gz")
except Exception as e: log("TEXT EXPORT FAILED", repr(e))
labels = S.get("https://huggingface.co/tphakala/Perch-v2-Models/resolve/main/full/perch_v2_labels.txt", timeout=60).text.strip().splitlines()[1:]; sci = [l for l in labels if " " in l and l[0].isupper() and "_" not in l]; log("labels", len(labels), "species-like", len(sci))
common = {}
try:
    r = S.get("https://api.ebird.org/v2/ref/taxonomy/ebird?fmt=csv", timeout=120); L = list(csv.DictReader(io.StringIO(r.text))); common = {x["SCIENTIFIC_NAME"]: x["COMMON_NAME"] for x in L}; log("ebird", r.status_code, len(L), sum(s in common for s in sci))
except Exception as e: log("EBIRD FAILED", repr(e))
india = []
for g, k, n in (("bird", 212, 900), ("mammal", 359, 300), ("amphibian", 131, 250), ("reptile", 11592253, 250)):
    for f in api("https://api.gbif.org/v1/occurrence/search", country="IN", taxonKey=k, facet="scientificName", facetLimit=n, limit=0).get("facets", []):
        for c in f["counts"]:
            q = c["name"].split()
            if len(q) > 1 and q[1].isalpha() and q[1].islower(): india.append(" ".join(q[:2]))
todo = [s for s in dict.fromkeys(india + sci) if s not in common]; log("without a common name", len(todo)); t1 = time.time()
for i in range(0, len(todo)):          # iNaturalist asks for about one request a second
    if time.time() - t1 > 60 * 14: break
    try:
        for x in S.get("https://api.inaturalist.org/v1/taxa", params=dict(q=todo[i], rank="species", per_page=3), timeout=20).json().get("results", []):
            if x["name"] == todo[i] and x.get("preferred_common_name"): common[todo[i]] = x["preferred_common_name"]; break
    except Exception: pass
    time.sleep(.75)
log("common names", len(common), "asked", i); allsci = list(dict.fromkeys(sci + india + [s["sci"] for s in SPECIES])); E = []
with torch.no_grad():
    for s in range(0, len(allsci), 64):
        E.append(T(model)(tok([f"a photo of {n}." for n in allsci[s:s + 64]])).numpy().astype(np.float16))
        if s % 3200 == 0: log("encoded", s, "/", len(allsci)); np.savez_compressed(OUT / "all_names.npz", names=np.array(allsci[:s + 64]), common=np.array([common.get(n, "") for n in allsci[:s + 64]]), emb=np.concatenate(E))
np.savez_compressed(OUT / "all_names.npz", names=np.array(allsci), common=np.array([common.get(n, "") for n in allsci]), emb=np.concatenate(E)); log("done", len(allsci))
