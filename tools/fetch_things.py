"""Everyday photos for teaching and testing "is this an animal at all?": COCO val2017, chosen to be balanced over objects, people and animals.
Only the fitted numbers are kept in the repository, never the photos. Writes data/raw/coco/things.json and data/raw/coco/img/."""
import collections, json, random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
D = Path(__file__).parents[1] / "data/raw/coco"; J = json.loads((D / "annotations/instances_val2017.json").read_text()); C = {c["id"]: c for c in J["categories"]}; I = {i["id"]: i for i in J["images"]}; A = collections.defaultdict(list)
for a in J["annotations"]:
    if not a["iscrowd"]: A[a["image_id"]].append((C[a["category_id"]]["name"], C[a["category_id"]]["supercategory"], a["area"] / I[a["image_id"]]["width"] / I[a["image_id"]]["height"], a["bbox"]))
crowd = {a["image_id"] for a in J["annotations"] if a["iscrowd"]}; random.seed(7); out, per = [], collections.Counter(); ids = sorted(A); random.shuffle(ids)
for i in ids:
    L = A[i]; an = [x for x in L if x[1] == "animal"]; n, s, big, _ = max(L, key=lambda x: x[2])
    if an: kind = "animal"; key = max(an, key=lambda x: x[2])[0]; most = 45; ok = max(x[2] for x in an) > .01
    elif n == "person": kind = key = "person"; most = 110; ok = big > .04
    else: kind = "object"; key = n; most = 40 if n == "bottle" else 11; ok = big > .03
    many = len({x[0] for x in an}) > 1
    if ok and (per[key] < most or many): per[key] += 1; W, H = I[i]["width"], I[i]["height"]; out.append(dict(id=i, kind=kind, main=key, group=s if kind == "object" else kind, share=round(big, 3), animals=[dict(name=x[0], share=round(x[2], 4), box=[round(x[3][0] / W, 4), round(x[3][1] / H, 4), round((x[3][0] + x[3][2]) / W, 4), round((x[3][1] + x[3][3]) / H, 4)]) for x in an], crowd=i in crowd))
(D / "img").mkdir(exist_ok=True)
def get(x):
    f = D / f"img/{x['id']}.jpg"
    for _ in range(4):
        if f.exists(): return True
        try: r = requests.get(f"http://images.cocodataset.org/val2017/{x['id']:012d}.jpg", timeout=25); r.raise_for_status(); f.write_bytes(r.content)
        except Exception: pass
    return f.exists()
with ThreadPoolExecutor(24) as T: ok = list(T.map(get, out))
out = [x for x, k in zip(out, ok) if k]; (D / "things.json").write_text(json.dumps(out)); print(len(out), collections.Counter(x["kind"] for x in out), collections.Counter(x["group"] for x in out), "several species:", sum(len({a["name"] for a in x["animals"]}) > 1 for x in out))
