"""Damaged, strange and hostile photos, and disagreements between the senses."""
import io
from pathlib import Path
import numpy as np, pytest
from PIL import Image
from rollcall import stress
from rollcall.predict import predict, plain
from test_sound import check, first
S = Path(__file__).parents[1] / "web/samples"; PHOTOS = dict(asian_koel="koel.jpg", tiger="clash.jpg", gaur="gaur.jpg"); r = np.random.default_rng(0)
def photo(code): return (S / PHOTOS[code]).read_bytes()
def enc(a, fmt="JPEG", mode=None): b = io.BytesIO(); im = a if isinstance(a, Image.Image) else Image.fromarray(a); (im.convert(mode) if mode else im).save(b, fmt); return b.getvalue()


@pytest.mark.parametrize("raw", [b"", b"\xff\xd8\xff", b"text" * 99, r.bytes(9000)], ids=["empty", "header only", "text", "random bytes"])
def test_unreadable(raw): assert check(predict(image=raw))["status"] == "unreadable"


@pytest.mark.parametrize("a", [np.zeros((400, 600, 3), np.uint8), np.full((400, 600, 3), 255, np.uint8), np.full((400, 600, 3), 90, np.uint8)], ids=["black", "white", "grey"])
def test_covered_lens(a): assert check(predict(image=enc(a)))["status"] == "unreadable"


def test_static_is_not_an_animal(): assert check(predict(image=enc(r.integers(0, 255, (480, 640, 3), dtype=np.uint8))))["status"] != "known"


@pytest.mark.parametrize("fmt,mode", [("PNG", "RGBA"), ("PNG", "P"), ("PNG", "L"), ("JPEG", "CMYK"), ("WEBP", None), ("BMP", None), ("TIFF", None)], ids=str)
def test_formats(fmt, mode): assert check(predict(image=enc(Image.open(io.BytesIO(photo("tiger"))).convert("RGB"), fmt, mode)))["candidates"]


def test_truncated_upload(): b = photo("tiger"); check(predict(image=b[: int(len(b) * .6)]))


def test_tiny_and_extreme_shapes():
    im = Image.open(io.BytesIO(photo("gaur"))).convert("RGB")
    for s in ((12, 12), (30, 30), (2000, 40), (40, 2000)): check(predict(image=enc(im.resize(s))))


def test_sideways_phone_photo():
    im = Image.open(io.BytesIO(photo("tiger"))).convert("RGB"); e = Image.Exif(); e[274] = 6; b = io.BytesIO(); im.rotate(90, expand=True).save(b, "JPEG", exif=e); a, c = predict(image=b.getvalue()), predict(image=photo("tiger")); assert a["candidates"][0]["code"] == c["candidates"][0]["code"]


@pytest.mark.parametrize("how", [["night"], ["blur"], ["block"], ["block", "blur", "night"]], ids=lambda h: "+".join(h))
def test_damage(how): check(predict(image=stress.image(photo("tiger"), how)))


def test_one_sense_broken_the_other_still_answers():
    o = check(predict(sound=b"broken", image=photo("tiger"))); assert o["status"] != "unreadable" and any("Recording" in n for n in o["notes"])
    o = check(predict(sound=first("asian_koel"), image=b"broken")); assert o["status"] != "unreadable" and any("Photo" in n for n in o["notes"])


def test_silent_recording_does_not_weaken_a_photo():
    a, b = predict(image=photo("tiger")), predict(sound=stress.wav(np.zeros(320000)), image=photo("tiger")); assert abs(a["probability"] - b["probability"]) < 1e-6


def test_disagreement_is_reported(): o = check(predict(sound=first("indian_peafowl"), image=photo("tiger"))); assert o["conflict"] > .5 and any("disagree" in x for x in o["because"]) or o["status"] != "known"


def test_place_can_flag_but_not_overrule():
    a, b = check(predict(image=photo("tiger"))), check(predict(image=photo("tiger"), elevation=8000)); assert a["best_guess"] == b["best_guess"]; assert any("Unusual" in x for x in b["because"]) and b["priority"] >= a["priority"]
