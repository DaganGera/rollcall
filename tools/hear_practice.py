"""Both listeners over a folder of recordings, once: the input of tools/tune_second_ear.py. K of N splits the work.

    python tools/hear_practice.py PRACTICE/wav FEATURES_0.npz 0 2"""
import glob, sys; from pathlib import Path
import numpy as np
R = Path(__file__).parents[1]; sys.path.insert(0, str(R)); from rollcall import second_ear as ear, sound as snd
D, OUT, K, N = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); keep = np.unique(ear.local()["perch"][ear.local()["perch"] >= 0]); F = {}
for f in sorted(glob.glob(D + "/*.wav"))[K::N]:
    x, _ = snd.read(f)
    if x is not None: k = Path(f).stem; F[k + "|p"] = snd.perch(snd.windows(x)[1])["logits"][:, keep].astype(np.float32); F[k + "|b"] = ear.birdnet(x)[None].astype(np.float16)
np.savez(OUT, keep=keep, **F); print(len(F) // 2, "recordings")
