"""Photograph in, evidence out: image health, animal boxes, one embedding per animal."""
import io
from pathlib import Path
import numpy as np
from PIL import Image, ImageFile, ImageOps
from .sound import session
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = 120_000_000
MEAN, STD = np.array([.48145466, .4578275, .40821073], np.float32), np.array([.26862954, .26130258, .27577711], np.float32)


def read(src):
    raw = src if isinstance(src, (bytes, bytearray)) else Path(src).read_bytes()
    try: im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))); im.load(); im = im.convert("RGB")
    except Exception: return None, ["file could not be decoded as an image"], {}
    if min(im.size) < 24: return None, [f"image is too small ({im.size[0]}x{im.size[1]})"], {}
    im.thumbnail((1600, 1600)); a = np.asarray(im.convert("L"), np.float32); s = im.convert("L"); s.thumbnail((400, 400)); b = np.asarray(s, np.float32); lap = b[1:-1, 1:-1] * 4 - b[:-2, 1:-1] - b[2:, 1:-1] - b[1:-1, :-2] - b[1:-1, 2:]
    rgb = np.asarray(im, np.float32); h = dict(brightness=float(a.mean()), contrast=float(a.std()), sharpness=float(lap.var()), grey=bool(np.abs(rgb[..., 0] - rgb[..., 2]).mean() < 4)); notes = []
    if h["contrast"] < 4: return None, ["blank frame: lens covered or exposure failed"], h
    if h["brightness"] < 35: notes.append("very dark")
    if h["sharpness"] < 40: notes.append("blurred")
    if h["grey"]: notes.append("infrared or night frame")
    return im, notes, h


def detect(im, floor=.15):
    """MegaDetector v6: returns animals as (x0, y0, x1, y1, confidence), plus people/vehicle flags."""
    W, H = im.size; r = 640 / max(W, H); w, h = max(1, round(W * r)), max(1, round(H * r)); c = Image.new("RGB", (640, 640), (114,) * 3); ox, oy = (640 - w) // 2, (640 - h) // 2; c.paste(im.resize((w, h), Image.BILINEAR), (ox, oy))
    p = session("megadetector_v6.onnx").run(None, {"images": (np.asarray(c, np.float32) / 255).transpose(2, 0, 1)[None]})[0][0].T; cl = p[:, 4:].argmax(1); cf = p[:, 4:].max(1); k = cf > .01; p, cl, cf = p[k], cl[k], cf[k]
    xy = np.stack([(p[:, 0] - p[:, 2] / 2 - ox) / r, (p[:, 1] - p[:, 3] / 2 - oy) / r, (p[:, 0] + p[:, 2] / 2 - ox) / r, (p[:, 1] + p[:, 3] / 2 - oy) / r], 1).clip(0, [W, H, W, H]); out = []; best = float(cf[cl == 0].max()) if (cl == 0).any() else 0.
    a = (cl == 0) & (cf > floor); B, C = xy[a], cf[a]; o = np.argsort(-C)
    while len(o) and len(out) < 8:
        i = o[0]; out.append((*B[i].tolist(), float(C[i]))); x0, y0, x1, y1 = np.maximum(B[i, 0], B[o, 0]), np.maximum(B[i, 1], B[o, 1]), np.minimum(B[i, 2], B[o, 2]), np.minimum(B[i, 3], B[o, 3]); I = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None); ar = lambda q: (q[..., 2] - q[..., 0]) * (q[..., 3] - q[..., 1]); o = o[I / (ar(B[i]) + ar(B[o]) - I + 1e-6) < .5]
    return out, best, dict(people=int(((cl == 1) & (cf > .4)).any()), vehicle=int(((cl == 2) & (cf > .4)).any()))


def crop(im, b):
    x0, y0, x1, y1 = b[:4]; s = max(x1 - x0, y1 - y0) * 1.15; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; W, H = im.size; return im.crop((int(max(0, cx - s / 2)), int(max(0, cy - s / 2)), int(min(W, cx + s / 2)), int(min(H, cy + s / 2))))


def embed(crops):
    X = []
    for c in crops:
        w, h = c.size; r = 224 / min(w, h); c = c.resize((max(224, round(w * r)), max(224, round(h * r))), Image.BICUBIC); w, h = c.size; l, t = round((w - 224) / 2), round((h - 224) / 2); X.append((np.asarray(c.crop((l, t, l + 224, t + 224)), np.float32) / 255 - MEAN) / STD)
    return session("bioclip2_night_int8.onnx").run(None, {"image": np.stack(X).transpose(0, 3, 1, 2).astype(np.float32)})[0]
