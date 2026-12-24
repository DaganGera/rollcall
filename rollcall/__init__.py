"""Roll Call. The maths here is many small steps, so one thread per process is several times faster than sixteen fighting each other."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
