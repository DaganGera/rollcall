import io
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from rollcall.anylist import Labels, resolve, parse, names
from rollcall.predict import predict
from rollcall.server import app
C = TestClient(app); S = Path(__file__).parents[1] / "web/samples"


def test_tokeniser_matches_the_original():
    import json, numpy as np; from rollcall import words
    for text, ids in json.loads((Path(__file__).parents[1] / "models/token_check.json").read_text()): assert words.tokens([text])[0][:len(ids)].tolist() == ids


@pytest.mark.parametrize("label,sci", [("Tiger", "Panthera tigris"), ("Panthera tigris", "Panthera tigris"), ("Asian_Koel", "Eudynamys scolopaceus"), ("01-great-hornbill", "Buceros bicornis"), ("GAUR", "Bos gaurus"), ("Nilgiri Tahr", "Nilgiritragus hylocrius")])
def test_names_in_any_style(label, sci): k, r = resolve(label); assert k == "species" and names()[0][r[0]] == sci


def test_special_labels(): assert [resolve(x)[0] for x in ("noise", "No_Animal", "Unknown", "hornbill")] == ["nothing", "nothing", "strange", "group"]


def test_list_can_be_text_or_file(tmp_path): f = tmp_path / "l.txt"; f.write_text("tiger\nleopard, gaur\n"); assert parse(str(f)) == parse("tiger, leopard;gaur") == ["tiger", "leopard", "gaur"]


@pytest.mark.parametrize("name,labels,want", [("hornbill", "tiger,great hornbill,asian koel,noise", "great hornbill"), ("koel", "indian pitta,asian koel,sambar", "asian koel"), ("tahr", "Nilgiritragus hylocrius,Bos gaurus,Rusa unicolor", "Nilgiritragus hylocrius"), ("hornbill", "tiger,asian koel,unknown", "unknown")])
def test_picks_from_the_list(name, labels, want): j = C.post("/api/predict", data=dict(sample=name, labels=labels)).json(); assert j["label"] == want and abs(sum(j["label_probabilities"].values()) - 1) < .01


def test_nonsense_list_does_not_crash(): j = C.post("/api/predict", data=dict(sample="koel", labels="qwxz;;,, ,noise")).json(); assert j["label"] in ("qwxz", "noise")


def test_learns_from_a_folder_of_examples_with_meaningless_names(tmp_path):
    import shutil; from rollcall.anylist import Labels
    for d, f in (("alpha", "hornbill"), ("beta", "pitta")): (tmp_path / d).mkdir(); [shutil.copy(p, tmp_path / d) for p in S.glob(f + ".*") if p.suffix in (".ogg", ".wav", ".mp3")]
    L = Labels(["alpha", "beta"]); assert L.learn(tmp_path)["sound"] == 2; p, used = L.score(predict(sound=S / "hornbill2.ogg")); assert used == ["sound"] and p[0] > .5
