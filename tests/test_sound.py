"""Damaged, strange and hostile recordings. The rule: always an answer, never an exception, never a confident lie."""
import io, struct
from pathlib import Path
import numpy as np, pytest, soundfile as sf
from rollcall import stress, sound as snd
from rollcall.predict import predict, plain, KNOWN
S = Path(__file__).parents[1] / "web/samples"; FILES = dict(asian_koel="koel.ogg", indian_peafowl="clash.ogg"); OK = {"known", "unfamiliar", "ambiguous", "noise", "unreadable"}; r = np.random.default_rng(0)
def first(code): return S / FILES[code]
def check(o):
    o = plain(o); assert o["status"] in OK and isinstance(o["answer"], str) and 0 <= o["probability"] <= 1 and 0 <= o["priority"] <= 100
    if o["status"] == "known": assert o["species"] in KNOWN and o["scientific"]
    if o["candidates"]: assert abs(sum(c["p"] for c in o["candidates"])) <= 1.001
    return o


@pytest.mark.parametrize("raw", [b"", b"RIFF", b"not audio at all" * 50, r.bytes(20000), stress.wav(np.zeros(1000))[:60]], ids=["empty", "header only", "text", "random bytes", "cut-off header"])
def test_unreadable(raw): assert check(predict(sound=raw))["status"] == "unreadable"


def test_silence_is_a_dead_sensor_not_a_species(): o = check(predict(sound=stress.wav(np.zeros(320000)))); assert o["status"] == "unreadable" and any("silent" in n for n in o["notes"])


@pytest.mark.parametrize("x", [r.normal(0, .1, 320000), np.sin(np.arange(320000) * .03) * .5, np.sign(np.sin(np.arange(320000) * .0098)) * .3, stress.rainfall(320000) * .5], ids=["white noise", "pure tone", "mains hum", "rain"])
def test_noise_is_never_named_as_a_species(x): assert check(predict(sound=stress.wav(x)))["status"] != "known"


@pytest.mark.parametrize("sr", [8000, 11025, 44100, 48000, 96000])
def test_sample_rates(sr):
    import soxr; x, _ = snd.read(first("asian_koel")); o = check(predict(sound=stress.wav(soxr.resample(x, 32000, sr), sr))); assert o["candidates"]


def test_invalid_samples(): x, _ = snd.read(first("asian_koel")); x[::1000] = np.nan; x[5::999] = np.inf; o = check(predict(sound=stress.wav(x))); assert any("invalid" in n for n in o["notes"])


def test_stereo_with_one_dead_channel():
    x, _ = snd.read(first("asian_koel")); b = io.BytesIO(); sf.write(b, np.stack([x, x * 0], 1), 32000, format="WAV"); a, c = predict(sound=b.getvalue()), predict(sound=stress.wav(x)); assert a["candidates"][0]["code"] == c["candidates"][0]["code"]


@pytest.mark.parametrize("how", [["short"], ["rain"], ["clip"], ["short", "rain", "clip"]], ids=lambda h: "+".join(h))
def test_damage(how): check(predict(sound=stress.sound(first("indian_peafowl").read_bytes(), how)))


def test_very_short(): check(predict(sound=stress.wav(r.normal(0, .1, 900)))); check(predict(sound=stress.wav(np.array([.5, -.5]))))


def test_long_recording(): x, _ = snd.read(first("asian_koel")); o = check(predict(sound=stress.wav(np.tile(x, 20)[:32000 * 240]))); assert o["sound"]["windows"] <= 12


@pytest.mark.parametrize("ctx", [dict(elevation=-9999), dict(elevation=1e9), dict(hour=99), dict(hour=-4), dict(habitat="the moon"), dict(elevation=float("nan"))], ids=str)
def test_absurd_context(ctx): check(predict(sound=first("asian_koel"), **ctx))


def test_media_is_playable(): o = plain(predict(sound=first("asian_koel"), media=True)); assert o["sound"]["audio"]["the recording"].startswith("data:audio/wav") and len(o["sound"]["spectrogram"]) == 250


def test_nothing_sent(): assert check(predict())["status"] == "unreadable"


def test_quiet_animal_late_in_a_long_recording_is_found():
    x, _ = snd.read(first("asian_koel")); q = np.concatenate([stress.rainfall(32000 * 25) * .02, x[:32000 * 10]]); o = check(predict(sound=stress.wav(q))); assert o["status"] != "noise"
