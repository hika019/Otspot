"""Measure model construction only, on the same generated LP and QP as issue 253."""

from statistics import median
from time import perf_counter

import numpy as np
import scipy.sparse as sp

import otspot


def main():
    n = 5000
    rng = np.random.default_rng(42)
    rows = [[((i + k) % n, float(v)) for k, v in enumerate(rng.uniform(0.5, 2, 5))]
            for i in range(n)]
    rhs = rng.uniform(5, 15, n)
    c = rng.uniform(-2, 2, n)
    diag = rng.uniform(1, 3, n)
    off = rng.uniform(0.05, 0.2, n - 1)
    a = sp.csc_matrix(([v for row in rows for j, v in row],
                       (np.repeat(np.arange(n), 5), [j for row in rows for j, v in row])))
    q = sp.diags([off, diag, off], [-1, 0, 1], format="csc")
    row_lower = np.full(n, -np.inf)
    lb = np.zeros(n)
    ub = np.full(n, 10.0)
    print(f"otspot {otspot.__version__}, A {a.shape}, nnz={a.nnz}, Q nnz={q.nnz}")

    for qp, name in [(False, "lp5k"), (True, "qp5k")]:
        for method in ["expression", "from_csc"]:
            if method == "from_csc" and not hasattr(otspot.Model, method):
                continue  # Baseline wheel
            times = []
            for _ in range(3):
                start = perf_counter()
                if method == "from_csc":
                    model, xs = otspot.Model.from_csc(
                        c, a, row_lower, rhs, lb=lb, ub=ub,
                        q=q if qp else None, name=name,
                    )
                else:
                    model = otspot.Model(name)
                    xs = [model.add_var(f"x{j}", 0.0, 10.0) for j in range(n)]
                    if qp:
                        obj = (0.5 * float(diag[0])) * xs[0].pow2()
                        obj += float(c[0]) * xs[0]
                        for j in range(1, n):
                            obj += (0.5 * float(diag[j])) * xs[j].pow2()
                            obj += float(off[j - 1]) * (xs[j - 1] * xs[j])
                            obj += float(c[j]) * xs[j]
                    else:
                        obj = float(c[0]) * xs[0]
                        for j in range(1, n):
                            obj += float(c[j]) * xs[j]
                    model.minimize(obj)
                    for i, terms in enumerate(rows):
                        expr = terms[0][1] * xs[terms[0][0]]
                        for j, v in terms[1:]:
                            expr += v * xs[j]
                        model.add_constraint(expr.leq(float(rhs[i])))
                times.append((perf_counter() - start) * 1000)
                del model, xs
                if method == "expression":
                    del obj, expr
            print(f"{name} {method} median {median(times):.3f} ms, samples {times}")


if __name__ == "__main__":
    main()
