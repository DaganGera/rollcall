"""Offline text encoder: turns any label into the same space as the photos. The tokeniser is CLIP's byte-pair encoding, rewritten here so that no extra library is needed."""
import gzip, html, re
from functools import lru_cache
import numpy as np
from .sound import session, MODELS
SPLIT = re.compile(r"<start_of_text>|<end_of_text>|'s|'t|'re|'ve|'m|'ll|'d|[^\W\d_]+|\d|(?:[^\s\w]|_)+", re.I)


@lru_cache
def _bytes():
    b = [*range(33, 127), *range(161, 173), *range(174, 256)]; c = b[:]; n = 0
    for i in range(256):
        if i not in b: b.append(i); c.append(256 + n); n += 1
    return dict(zip(b, map(chr, c)))


@lru_cache
def _tables():
    m = gzip.open(MODELS / "bpe_simple_vocab_16e6.txt.gz").read().decode("utf-8").split("\n")[1:49152 - 256 - 2 + 1]; m = [tuple(x.split()) for x in m]; v = list(_bytes().values()); v = v + [x + "</w>" for x in v] + ["".join(x) for x in m] + ["<start_of_text>", "<end_of_text>"]
    return {x: i for i, x in enumerate(v)}, {x: i for i, x in enumerate(m)}


def _bpe(w):
    ids, rank = _tables(); p = [*w[:-1], w[-1] + "</w>"]
    while len(p) > 1:
        r, i = min((rank.get((p[i], p[i + 1]), 1 << 30), i) for i in range(len(p) - 1))
        if r == 1 << 30: break
        a, b = p[i], p[i + 1]; q, i = [], 0
        while i < len(p):
            if i < len(p) - 1 and p[i] == a and p[i + 1] == b: q.append(a + b); i += 2
            else: q.append(p[i]); i += 1
        p = q
    return [ids[x] for x in p]


def tokens(texts, n=77):
    out = np.zeros((len(texts), n), np.int64); B = _bytes()
    for k, t in enumerate(texts):
        t = " ".join(html.unescape(html.unescape(str(t))).split()).lower(); s = [49406]
        for w in SPLIT.findall(t): s += _bpe("".join(B[b] for b in w.encode("utf-8")))
        s = s[:n - 1] + [49407]; out[k, :len(s)] = s
    return out


def encode(texts): return np.concatenate([session("bioclip2_text_int8.onnx").run(None, {"tokens": tokens(texts[i:i + 32])})[0] for i in range(0, len(texts), 32)]).astype(np.float32)
