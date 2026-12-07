#!/usr/bin/env python3
"""Exact (bit-true) PSD decision for the stored rounded dense W^2.

Symmetric fraction-free LDL (Bareiss) on the exact integer matrix
M_int = 2^K * M~ (dyadic entries scaled to integers). Inertia via Jacobi's
law on exact pivots:
  D_k = p_k / p_{k-1};  #{negative eigenvalues} = #{k : sign(D_k) < 0}
as long as no *serious* breakdown. Zero pivot:
  - nonzero coupling below  -> 2x2 section [[0,v],[v,d]], det=-v^2<0
                              -> indefinite (negative Rayleigh quotient)
  - zero coupling           -> exact zero block; restart on trailing part.
Early return 'neg' on the first negative D_k or serious breakdown.
"""


def to_int_matrix(M):
    """float matrix -> integer matrix by a common power of two."""
    kmax = 0
    for row in M:
        for x in row:
            if x == 0.0:
                continue
            import math
            m, e = math.frexp(x)   # x = m*2^e, m in [0.5,1)
            # exact dyadic: x = a * 2^-k with k = 1074 at most; mantissa is 53-bit
            # integer representation: int(x.as_integer_ratio()[0] << ...)
            num, den = x.as_integer_ratio()
            # den = 2^d
            k = den.bit_length() - 1
            if k > kmax:
                kmax = k
    S = 1 << kmax
    return [[int(round(x * S)) for x in row] for row in M]


def psd_decision(M):
    """M: square symmetric float matrix (bit-exact floats). -> 'psd' | 'neg'
    'neg' iff the EXACT real matrix with these bit entries has min eig < 0.

    Exact symmetric Bareiss (fraction-free) LDL. Divisor at step i is the
    pivot p_{i-2} (two steps back); all divisions are exact (Bareiss
    identity). Inertia via Jacobi: under the invariant that all D_k so far
    were > 0 (else we already returned 'neg'), D_i < 0 iff p_i < 0.
    Trailing blocks are positive multiples of Schur complements because all
    prefix leading minors are > 0 under the invariant (prefix PD), so zero
    patterns and definiteness carry over exactly.
    """
    A = to_int_matrix(M)
    n = len(A)
    p_prev = 1     # Bareiss divisor: pivot used one step back
    i = 0
    while i < n:
        piv = A[i][i]
        # upper-triangle storage only: coupling below reads A[i][j]
        coupled = any(A[i][j] != 0 for j in range(i + 1, n))
        if piv == 0:
            if coupled:
                return 'neg'        # [[0,v],[v,d]] section, det = -v^2 < 0
            # benign zero block: decoupled; restart chain on trailing block
            p_prev = 1
            i += 1
            continue
        if piv < 0:
            return 'neg'            # D_i < 0 under all-positive invariant
        # Bareiss update of trailing block (upper triangle only), divisor
        # = pivot one step back (a^{(k-2)}_{k-2,k-2}); divisions exact.
        pp = p_prev
        rowi = A[i]
        for j in range(i + 1, n):
            aji = rowi[j]
            rowj = A[j]
            for k in range(j, n):
                num = piv * rowj[k] - aji * rowi[k]
                assert num % pp == 0, 'Bareiss division not exact'
                rowj[k] = num // pp
        p_prev = piv
        i += 1
    return 'psd'


def dense_w2_entries(w, det_w, fused=False):
    d = len(w)
    M = [[0.0] * d for _ in range(d)]
    if fused:
        import ctypes
        _libm = ctypes.CDLL('libm.so.6')
        _libm.fma.restype = ctypes.c_double
        _libm.fma.argtypes = [ctypes.c_double] * 3
        fma = _libm.fma
    for c in range(d):
        for r in range(c + 1):
            j_rc = 0.0 if r != c else (1.0 if r == 0 else -1.0)
            if fused:
                val = fma(2.0 * w[r], w[c], -det_w * j_rc)
            else:
                val = 2.0 * w[r] * w[c] - det_w * j_rc
            M[r][c] = val
            M[c][r] = val
    return M
