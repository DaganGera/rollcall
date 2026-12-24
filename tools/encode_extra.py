"""Turns the insect, spider, plant and fungus names into the photo encoder's space: models/other_life.npz. Run fetch_extra.py and name_extra.py first."""
import json, sys; from pathlib import Path
R = Path(__file__).parents[1]; sys.path.insert(0, str(R))
import numpy as np
from rollcall import words
D = R / "data/raw/extra"; N = json.loads((D / "names.json").read_text()); C = json.loads((D / "common.json").read_text()) if (D / "common.json").exists() else {}; sci = list(N); T = R / "data/raw/extra/emb.npy"
E = np.load(T) if T.exists() else np.concatenate([words.encode([f"a photo of {s}." for s in sci[i:i + 32]]) for i in range(0, len(sci), 32)]); np.save(T, E)
np.savez_compressed(R / "models/other_life.npz", names=np.array(sci), common=np.array([C.get(s, "") for s in sci]), group=np.array([N[s] for s in sci]), emb=E.astype(np.float16)); print(E.shape, sum(bool(C.get(s)) for s in sci), "with a common name", (R / "models/other_life.npz").stat().st_size // 1024, "KB")
