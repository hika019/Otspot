import sys, random; sys.path.insert(0, 'scripts')
import numpy as np
from fractions import Fraction as F
from exact_psd import psd_decision, to_int_matrix
random.seed(1)


def frac_ldl(M):
    n = len(M); A = [[F(x) for x in row] for row in M]
    pivs = []
    for i in range(n):
        piv = A[i][i]
        if piv == 0:
            if any(A[j][i] != 0 for j in range(i + 1, n)):
                return pivs, 'zerobreak'
            continue
        pivs.append(piv)
        for j in range(i + 1, n):
            mij = A[j][i]
            if mij == 0:
                continue
            for k in range(j, n):
                A[j][k] -= mij * A[i][k] / piv
    return pivs, 'ok'


found = 0
for trial in range(600):
    n = random.choice([2, 3, 4, 5])
    A = np.random.randn(n, n)
    s = 10.0 ** random.randint(-12, 2)
    M = (A + A.T) / 2 * s
    M = [[float(x) for x in row] for row in M]
    ev = np.linalg.eigvalsh(np.array(M))
    tol = 1e-9 * max(1.0, np.abs(ev).max())
    truth = 'neg' if ev[0] < -tol else ('psd' if ev[0] > tol else None)
    dec = psd_decision(M)
    if truth == 'neg' and dec == 'psd':
        pivs, st = frac_ldl(M)
        print('trial', trial, 'n', n)
        print(' ev', ev)
        print(' frac pivs', [float(p) for p in pivs], st,
              'signs', [1 if p > 0 else -1 for p in pivs])
        print(' M', M)
        print(' bareiss int pivs:', end=' ')
        # replay bareiss to see pivots
        Aint = to_int_matrix(M)
        nn = len(Aint)
        p_prev = 1
        i = 0
        while i < nn:
            piv = Aint[i][i]
            coupled = any(Aint[j][i] != 0 for j in range(i + 1, nn))
            if piv == 0:
                print(f'[i={i} piv0 coupled={coupled} restart]', end=' ')
                p_prev = 1
                i += 1
                continue
            pp = p_prev
            for j in range(i + 1, nn):
                aji = Aint[j][i]
                rowj = Aint[j]
                rowi = Aint[i]
                for k in range(j, nn):
                    rowj[k] = (piv * rowj[k] - aji * rowi[k]) // pp
            print(f'{piv/pp if False else float(piv)/float(pp)}', end=' ')
            p_prev = piv
            i += 1
        print()
        found += 1
        if found >= 2:
            break
