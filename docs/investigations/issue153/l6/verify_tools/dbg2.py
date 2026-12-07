import sys
sys.path.insert(0, 'scripts')
from exact_psd import to_int_matrix, psd_decision

M = [[9.166652378707094e-09, 2.1713806568811288e-09, -1.7815653922649111e-09],
     [2.1713806568811288e-09, 3.4567832057015375e-09, 7.805646505959306e-09],
     [-1.7815653922649111e-09, 7.805646505959306e-09, 4.701446052521345e-09]]

A = to_int_matrix(M)
n = 3
for r in A:
    print(r)
p_im2 = 1
p_im1 = 1
i = 0
while i < n:
    piv = A[i][i]
    print(f'step {i}: piv = {piv}')
    pp = p_im2
    for j in range(i + 1, n):
        for k in range(j, n):
            num = piv * A[j][k] - A[j][i] * A[i][k]
            q, r = divmod(num, pp)
            print(f'  upd({j},{k}) num/pp = {num}/{pp} = {q} rem {r}')
            A[j][k] = q
    p_im2, p_im1 = p_im1, piv
    i += 1

import numpy as np
print('np eig', np.linalg.eigvalsh(np.array(M)))
from fractions import Fraction as F

def det_frac(M):
    A = [[F(x) for x in row] for row in M]
    n = len(A)
    # exact det via fraction-free Bareiss
    prev = 1
    sign = 1
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j, n):
                A[j][k] = (A[i][i] * A[j][k] - A[j][i] * A[i][k])
                if i > 0:
                    assert A[j][k] % prev == 0 if A[j][k].denominator == 1 else True
                    A[j][k] = A[j][k] / prev
        prev = A[i][i] if A[i][i] != 0 else prev
    return A[n-1][n-1]
print('det2 exact', float(det_frac(M)))
print('decision', psd_decision(M))
