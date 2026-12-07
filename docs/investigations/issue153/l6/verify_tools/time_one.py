import sys, random, time
sys.path.insert(0, 'scripts')
import numpy as np
from exact_psd import dense_w2_entries, to_int_matrix
random.seed(11)
d = 27
w1 = [random.gauss(0, 1) for _ in range(d - 1)]
w1 = [x * 1000.0 for x in w1]
tau = sum(x * x for x in w1) ** 0.5
w0 = tau * (1 + 1e-8)
w = [w0] + w1
tail = 0.0
for a in w1:
    tail = tail + a * a
det_w = w[0] * w[0] - tail
M = dense_w2_entries(w, det_w)
t0 = time.time()
A = to_int_matrix(M)
print('scale', time.time() - t0,
      'maxbits', max(x.bit_length() for r in A for x in r), flush=True)
n = 27
p_im2 = 1
p_im1 = 1
i = 0
while i < n:
    piv = A[i][i]
    pp = p_im2
    t = time.time()
    rowi = A[i]
    for j in range(i + 1, n):
        aji = rowi[j]
        rowj = A[j]
        for k in range(j, n):
            rowj[k] = (piv * rowj[k] - aji * rowi[k]) // pp
    dt = time.time() - t
    print(i, 'pivbits', piv.bit_length(), 'ppbits', pp.bit_length(),
          't', round(dt, 3), flush=True)
    p_im2, p_im1 = p_im1, piv
    i += 1
