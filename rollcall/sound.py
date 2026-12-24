"""Recording in, evidence out. Every failure becomes a stated reason, never a crash."""
import io, subprocess, tempfile, threading
from pathlib import Path
import numpy as np, soundfile as sf, soxr

SR, WIN = 32000, 160000
MODELS = Path(__file__).parents[1] / "models"
_lock, _sess = threading.Lock(), {}


def session(name, threads=4):
    import onnxruntime as ort
    with _lock:
        if name not in _sess:
            o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.add_session_config_entry("session.intra_op.allow_spinning", "0"); o.log_severity_level = 3
            _sess[name] = ort.InferenceSession(str(MODELS / name), o, providers=["CPUExecutionProvider"])
        return _sess[name]


def read(src, max_seconds=300):
    """Any container, rate or channel count to mono 32 kHz. Returns (samples or None, notes)."""
    raw = src if isinstance(src, (bytes, bytearray)) else Path(src).read_bytes(); notes = []
    if len(raw) < 64: return None, ["file is empty"]
    try:
        with sf.SoundFile(io.BytesIO(raw)) as f: x, sr = f.read(int(max_seconds * f.samplerate), dtype="float32", always_2d=True), f.samplerate
    except Exception:
        try:
            with tempfile.NamedTemporaryFile() as f:      # phone formats keep their index at the end, so a pipe will not do
                f.write(raw); f.flush(); q = subprocess.run(["ffmpeg", "-v", "quiet", "-protocol_whitelist", "file", "-i", f.name, "-t", str(max_seconds), "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, timeout=60)
            x, sr = np.frombuffer(q.stdout, np.float32)[:, None], SR
        except Exception: return None, ["file could not be decoded as audio"]
    if x.size == 0: return None, ["file could not be decoded as audio"]
    if not np.isfinite(x).all(): notes.append("contained invalid samples, replaced by silence"); x = np.nan_to_num(x, nan=0, posinf=0, neginf=0)
    clip = float((np.abs(x) > .985).mean())
    if clip > .01: notes.append(f"clipped ({clip:.0%} of samples)")
    ch = np.sqrt((x ** 2).mean(0)); x = x[:, ch > ch.max() * .05].mean(1) if x.shape[1] > 1 and ch.max() > 0 else x[:, 0]       # ignore dead channels
    if sr != SR:
        if sr < 16000: notes.append(f"low sample rate ({sr} Hz): calls above {sr // 2} Hz cannot be heard")
        x = soxr.resample(x, sr, SR)
    x = x - x.mean()
    if len(x) < SR * 5: notes.append(f"short clip ({len(x) / SR:.1f} s), padded to 5 s")
    if np.sqrt((x ** 2).mean()) < 2e-4: return None, notes + ["silent: the sensor recorded nothing usable"]
    return x.astype(np.float32), notes


def norm(x): return x / (np.abs(x).max() + 1e-6) * .25


def liveliness(x, st): d = np.abs(np.diff(x, prepend=0)); return np.array([np.percentile(d[s:s + WIN].reshape(-1, 800).max(1), 90) for s in st])


def windows(x, limit=12):
    """Five-second windows, half overlapping; the liveliest are kept if there are too many."""
    if len(x) < WIN: x = np.pad(x, (0, WIN - len(x)))
    st = np.arange(0, len(x) - WIN + 1, WIN // 2)
    if len(st) > limit:
        st = np.sort(st[np.argsort(-liveliness(x, st))[:limit]])
    return st / SR, np.stack([norm(x[s:s + WIN]) for s in st])


def perch(w):
    s = session("perch_v2.onnx"); out = [s.run(None, {"inputs": w[i:i + 4].astype(np.float32)}) for i in range(0, len(w), 4)]
    emb, cells, spec, logits = (np.concatenate([o[k] for o in out]) for k in range(4)); return dict(emb=emb, cells=cells, spec=spec, logits=logits)


def keep_cells(x, mask):
    """Play back only chosen cells of the 16 (time) x 4 (frequency) grid."""
    from scipy.signal import stft, istft
    f, t, Z = stft(x, SR, nperseg=1024); mel = lambda h: 2595 * np.log10(1 + h / 700); edges = np.linspace(mel(60), mel(16000), 5)
    fb = np.clip(np.searchsorted(edges, mel(f), "right") - 1, 0, 3); tb = np.clip((t / 5 * 16).astype(int), 0, 15); M = mask[tb][:, fb].T.astype(float)
    k = np.ones(5) / 5; M = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 1, M); return norm(istft(Z * M, SR, nperseg=1024)[1][:WIN].astype(np.float32))
