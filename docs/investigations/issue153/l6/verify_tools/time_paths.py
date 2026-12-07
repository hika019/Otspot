import sys, random, time
sys.path.insert(0, 'scripts')
import numpy as np
from fractions import Fraction as F
from exact_psd import psd_decision, dense_w2_entries, to_int_matrix
random.seed(11)


def gersh_psd(M):
    A = to_int_matrix(M)
    n = len(A)
    for i in range(n):
        s = A[i][i] - sum(abs(A[i][j]) for j in range(n) if j != i)
        if s < 0:
            return False
    return True


def rayleigh_neg(M, v):
    """exact v^T M v with dyadic v (list of floats)."""
    n = len(M)
    q = F(0)
    vf = [F(x) for x in v]
    for i in range(n):
        if vf[i] == 0:
            continue
        vi = vf[i]
        row = M[i]
        q += vi * vi * F(row[i])
        for j in range(i + 1, n):
            q += 2 * vi * vf[j] * F(row[j])
    return q < 0


# timing on hard near-wall arrow matrices
ts = []
for trial in range(8):
    d = 27
    w1 = [random.gauss(0, 1) for _ in range(d - 1)]
    scale = 1000.0
    w1 = [x * scale for x in w1]
    tau = sum(x * x for x in w1) ** 0.5
    w0 = tau * (1 + 1e-8)
    w = [w0] + w1
    tail = 0.0
    for a in w1:
        tail = tail + a * a
    det_w = w[0] * w[0] - tail
    M = dense_w2_entries(w, det_w)
    ev, V = np.linalg.eigh(np.array(M))
    t0 = time.time()
    g = gersh_psd(M)
    t1 = time.time()
    r = rayleigh_neg(M, V[:, 0]) if ev[0] < 0 else None
    t2 = time.time()
    dec = psd_decision(M)
    t3 = time.time()
    print(f'ev0={ev[0]:.3e} scale={abs(ev).max():.3e} gersh={g}({t1-t0:.3f}s) '
          f'rayneg={r}({t2-t1:.3f}s) bareiss={dec}({t3-t2:.3f}s) '
          f'npneg={ev[0] < 0}')
    ts.append(t3 - t2)
print('bareiss median', np.median(ts))
