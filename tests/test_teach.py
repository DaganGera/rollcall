import io
import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from rollcall import teach
from rollcall.server import app
C = TestClient(app)


@pytest.fixture(autouse=True)
def own_memory(tmp_path, monkeypatch): monkeypatch.setattr(teach, "STORE", tmp_path / "taught.npz")          # never touch what the user has taught


def ask(s): return C.post("/api/predict", data=dict(sample=s)).json()


def test_one_example_is_enough_and_can_be_forgotten():
    before = ask("hornbill2"); assert before["status"] == "unfamiliar"
    r = C.post("/api/teach", data=dict(name="Great hornbill", sample="hornbill")).json(); assert r["taught"][0]["name"] == "Great hornbill"
    a = ask("hornbill2"); assert a["status"] == "known" and a["answer"] == "Great hornbill"
    assert ask("koel")["answer"] == "Asian koel" and ask("pitta")["status"] == "unfamiliar"                  # neither a known species nor another stranger is swept up
    C.post("/api/forget", data=dict(name="Great hornbill")); assert ask("hornbill2")["status"] == "unfamiliar" and C.get("/api/taught").json() == []


@pytest.mark.parametrize("name", ["", "   ", "<>"])
def test_a_name_is_needed(name): assert C.post("/api/teach", data=dict(name=name, sample="hornbill")).status_code == 422 and not teach.load()


def test_nothing_to_learn_from_an_empty_photo():
    b = io.BytesIO(); Image.new("RGB", (400, 300)).save(b, "JPEG"); assert C.post("/api/teach", data=dict(name="Ghost"), files=dict(image=("a.jpg", b.getvalue()))).status_code == 422 and not teach.load()


def test_markup_in_a_name_is_removed(): assert "<" not in C.post("/api/teach", data=dict(name="<b>Hornbill</b>", sample="hornbill")).json()["name"]


def test_visitors_do_not_share_names(tmp_path, monkeypatch):
    monkeypatch.setattr(teach, "STORE", tmp_path / "taught.npz"); e = np.ones(8, np.float32); t = teach.VISITOR.set("a" * 32); teach.teach("Civet", "photo", e); assert "Civet" in teach.load()
    teach.VISITOR.set("b" * 32); assert teach.load() == {}
    teach.VISITOR.reset(t); assert teach.load() == {}
