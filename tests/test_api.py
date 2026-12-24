from pathlib import Path
import csv, subprocess, sys
import pytest
from fastapi.testclient import TestClient
from rollcall.server import app
from test_sound import first
from test_image import photo
C = TestClient(app); ROOT = Path(__file__).parents[1]


def test_pages(): assert C.get("/").status_code == 200 and len(C.get("/api/ghost").json()["q"]) == 1200 and C.get("/api/samples").json()


def test_predict(): j = C.post("/api/predict", files=dict(sound=("a.ogg", first("asian_koel").read_bytes()), image=("a.jpg", photo("asian_koel"))), data=dict(elevation="600", hour="6")).json(); assert j["status"] and j["sound"]["audio"] and j["image"]["preview"]


@pytest.mark.parametrize("d", [dict(elevation="high", hour="noon"), dict(elevation="", hour="", breaks="nonsense"), dict(habitat="<script>")], ids=str)
def test_malformed_fields(d): assert C.post("/api/predict", files=dict(image=("a.jpg", photo("tiger"))), data=d).status_code == 200


def test_errors_are_explained(): assert C.post("/api/predict").status_code == 422 and C.post("/api/predict", data=dict(sample="nope")).status_code == 404


@pytest.mark.parametrize("b", ["rain", "mute", "short,clip", "night,blur,block", "nosound", "noimage", "mute,noimage"])
def test_breaks(b): j = C.post("/api/predict", data=dict(sample="koel", breaks=b)); assert j.status_code == 200 and j.json()["status"]


def test_batch(): j = C.post("/api/batch", files=[("files", ("x.ogg", first("asian_koel").read_bytes())), ("files", ("x.jpg", photo("asian_koel"))), ("files", ("y.jpg", b"bad")), ("files", ("z.txt", b"?"))]).json(); assert [o["name"] for o in j] == ["x", "y"] and j[1]["status"] == "unreadable"


def test_folder_command(tmp_path):
    (tmp_path / "in").mkdir(); (tmp_path / "in/a.jpg").write_bytes(photo("tiger")); (tmp_path / "in/b.ogg").write_bytes(first("asian_koel").read_bytes()); (tmp_path / "in/notes.txt").write_text("skip"); (tmp_path / "m.csv").write_text("Name,Elevation,Hour\na.jpg,900,\nb,abc,6\n"); subprocess.run([sys.executable, "-m", "rollcall.predict", "--folder", str(tmp_path / "in"), "--meta", str(tmp_path / "m.csv"), "--out", str(tmp_path / "o.csv")], cwd=ROOT, check=True, timeout=100); R = list(csv.DictReader(open(tmp_path / "o.csv"))); assert [x["name"] for x in R] == ["a", "b"] and all(x["status"] for x in R)
