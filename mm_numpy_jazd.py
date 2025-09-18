# --- Evita paralelismo interno de BLAS para medir joblib limpiamente ---
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import time
import numpy as np
from joblib import Parallel, delayed
import pandas as pd

# ======================
# Parámetros
# ======================
N = 4096        # cámbialo a 4096 si quieres (será mucho más lento)
MAX_JOBS = 8    # probaremos p = 1..8
REPEATS = 1     # repeticiones por p para promediar

# Matrices
A = np.ones((N, N), dtype=np.float64)
B = np.ones((N, N), dtype=np.float64)

def compute_row(i):
    # fila i de A por matriz B → vector 1xN
    return np.dot(A[i, :], B)

def run_for_p(p: int):
    elapsed_acc = []
    gflops_acc = []
    for _ in range(REPEATS):
        t0 = time.time()
        # Usa hilos para evitar copias de A/B (prefer="threads")
        C_rows = Parallel(n_jobs=p, prefer="threads")(delayed(compute_row)(i) for i in range(N))
        C = np.vstack(C_rows)
        t1 = time.time()
        elapsed = t1 - t0
        gflops = (2 * (N**3)) / 1e9 / elapsed
        # toque para evitar optimización
        _ = C[0, 0]
        elapsed_acc.append(elapsed)
        gflops_acc.append(gflops)
    return float(np.mean(elapsed_acc)), float(np.mean(gflops_acc))

# Barrido p = 1..MAX_JOBS
rows = []
T1 = None
for p in range(1, MAX_JOBS + 1):
    Tp, gflops = run_for_p(p)
    if p == 1:
        T1 = Tp
    S = T1 / Tp
    E = S / p
    rows.append({"N": N, "p": p, "Tiempo_s": Tp, "GFLOPs": gflops, "Speedup_S": S, "Eficiencia_E": E})

# Exportar CSV
df = pd.DataFrame(rows)
df.to_csv("mediciones_paralelo.csv", index=False)
