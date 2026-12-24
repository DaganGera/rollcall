"""Ways to damage an observation. Used by the test bench and by the edge-case tests, so both exercise the same thing."""
import io
import numpy as np, soundfile as sf
from PIL import Image, ImageFilter
from . import sound as snd


def wav(x, sr=snd.SR): b = io.BytesIO(); sf.write(b, np.asarray(x, np.float32), sr, format="WAV", subtype="FLOAT"); return b.getvalue()


def rainfall(n, seed=0):
    """Synthetic rain: hiss plus many short drops."""
    r = np.random.default_rng(seed); x = r.normal(0, .25, n); i = r.integers(0, n - 400, n // 260); a = r.exponential(1, len(i))[:, None] * np.exp(-np.arange(300) / 45) * r.normal(0, 1, (len(i), 300)); np.add.at(x, i[:, None] + np.arange(300), a); return (x / np.abs(x).max()).astype(np.float32)


def sound(raw, how):
    x, _ = snd.read(raw)
    if x is None: return raw
    for h in how:
        if h == "short": e = np.convolve(np.abs(x), np.ones(3200), "same"); c = int(e.argmax()); x = x[max(0, c - 16000):c + 16000]
        if h == "rain": n = rainfall(len(x)); x = x + n * np.sqrt((x ** 2).mean() / (n ** 2).mean()) * 1.4
        if h == "clip": x = np.clip(x / (np.abs(x).max() + 1e-9) * 12, -1, 1)
        if h == "mute": x = x * 0
    return wav(x)


def image(raw, how):
    im = Image.open(io.BytesIO(raw)).convert("RGB"); r = np.random.default_rng(4)
    for h in how:
        if h == "blur": im = im.filter(ImageFilter.GaussianBlur(max(im.size) / 130))
        if h == "night":
            g = np.asarray(im.convert("L"), np.float32) / 255; H, W = g.shape; yy, xx = np.mgrid[:H, :W]; g = g ** 1.6 * 100 * np.clip(1.25 - ((yy / H - .5) ** 2 + (xx / W - .5) ** 2) * 2.2, .1, 1.2) + r.normal(0, 9, g.shape); im = Image.fromarray(np.clip(g, 0, 255).astype(np.uint8)).convert("RGB")
        if h == "block":
            a = np.asarray(im).copy(); H, W, _ = a.shape
            for k in range(5):
                x0, w, sl, c = r.integers(0, W), int(W * r.uniform(.05, .11)), r.uniform(-.5, .5), np.array([44, 66, 28]) * r.uniform(.6, 1.5)
                for y in range(H): s = int(x0 + sl * y); a[y, max(0, s):max(0, min(W, s + w))] = np.clip(c + r.normal(0, 8, 3), 0, 255)
            im = Image.fromarray(a)
    b = io.BytesIO(); im.save(b, "JPEG", quality=92); return b.getvalue()
