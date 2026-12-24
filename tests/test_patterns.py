"""Folders: copies are spotted, unfamiliar animals of one kind share a pattern, and different ones do not."""
import csv, io, json, shutil, subprocess, sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parents[1]))
import numpy as np
from PIL import Image
from rollcall import patterns as P
from rollcall.predict import predict, arranged
S = Path(__file__).parents[1] / "web/samples"


def saved_again(p): im = Image.open(p).convert("RGB"); im.thumbnail((700, 700)); b = io.BytesIO(); im.save(b, "JPEG", quality=70); return b.getvalue()


def test_copies_and_patterns():
    o = [predict(image=S / "hornbill.jpg", name="a"), predict(image=S / "hornbill2.jpg", name="b"), predict(image=saved_again(S / "hornbill.jpg"), name="copy"), predict(image=S / "tahr.jpg", name="t"), predict(image=S / "bottle.jpg", name="x"), predict(image=b"bad", name="bad")]
    r, p = arranged(o); r = {x["name"]: x for x in r}; assert r["copy"]["duplicate_of"] == "a" and [n for n, x in r.items() if x["duplicate_of"]] == ["copy"]
    assert r["a"]["pattern"] == r["b"]["pattern"] == r["copy"]["pattern"] is not None and r["t"]["pattern"] is None and r["x"]["pattern"] is None and r["bad"]["pattern"] is None; assert p[0]["separate_files"] == 2 and p[0]["size"] == 3; json.dumps(r)


def test_nothing_to_group(): assert arranged([]) == ([], []) and arranged([predict(image=S / "gaur.jpg", name="g")])[1] == []


def fake(e, status="unfamiliar", key="sound", name="n"): return dict(name=name, status=status, priority=5, lead=None, **{key: dict(emb=np.asarray(e, np.float32)[None], found=True)})


def test_known_animals_are_left_out_and_sounds_group():
    r = np.random.default_rng(0); a, b = P.middle("sound") + r.normal(0, .03, (2, 1536)); o = [fake(a + r.normal(0, .008, 1536), name=f"a{i}") for i in range(3)] + [fake(b + r.normal(0, .008, 1536), name=f"b{i}") for i in range(2)] + [fake(a, "known", name="k")]; m, p = P.arrange(o); g = [x["pattern"] for x in m]
    assert g[0] == g[1] == g[2] != g[3] == g[4] and g[5] is None and len(p) == 2


def test_command_line(tmp_path):
    d = tmp_path / "in"; d.mkdir(); shutil.copy(S / "tahr.jpg", d / "one.jpg"); (d / "two.jpg").write_bytes(saved_again(S / "tahr.jpg")); out = tmp_path / "o.csv"
    subprocess.run([sys.executable, "-m", "rollcall.predict", "--folder", str(d), "--out", str(out)], check=True, cwd=Path(__file__).parents[1]); q = list(csv.DictReader(open(out))); assert q[1]["duplicate_of"] == "one" and q[0]["pattern"] == q[1]["pattern"] == "1"; assert "copies" in json.loads((tmp_path / "o_patterns.json").read_text())[0]["note"]
