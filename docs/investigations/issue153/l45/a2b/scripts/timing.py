#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""B(7): 良条件入力の時間コスト (10^6 呼出し, d=3 と d=17)."""
import timeit
import math
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f1_lib as F

rng = random.Random(1)
N = 200_000


def make_blocks(d, n=64):
    out = []
    for _ in range(n):
        t = [rng.gauss(0, 1) for _ in range(d - 1)]
        T = sum(x * x for x in t)
        out.append([math.sqrt(T * 1.25)] + t)   # well inside cone
    return out


def bench():
    res = {}
    kernels = {
        'a_naive': lambda v: F.jdet_naive(v),
        'b_fma': lambda v: F.jdet_fma(v),
        'c_neumaier': lambda v: F.jdet_neumaier(v),
        'd_eft': lambda v: F.jdet_eft(v),
        'd_eft_adapt': lambda v: (lambda t: t[0] if abs(t[0]) > t[1]
                                  else 1)(F.jdet_eft(v)),
        'e_dd': lambda v: F.jdet_dd(v),
        'f_factored': lambda v: F.jdet_factored(v),
        'f_factored_noprescale': lambda v: F.jdet_factored(v, prescale=False),
    }
    for d in (3, 17):
        blocks = make_blocks(d)
        for name, fn in kernels.items():
            code = compile("for k in range(n): fn(blocks[k % len(blocks)])", '<b>', 'exec')
            t0 = timeit.default_timer()
            exec(code, {'fn': fn, 'blocks': blocks, 'n': N})
            dt = timeit.default_timer() - t0
            res[f'{name}@d{d}'] = round(dt / N * 1e9, 1)   # ns/call
    return res


if __name__ == '__main__':
    r = bench()
    out = {'ns_per_jdet_call': r, 'n': N}
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    with open(os.path.join(out_dir, 'timing.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
