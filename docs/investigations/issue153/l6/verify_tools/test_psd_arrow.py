import sys, random
sys.path.insert(0, 'scripts')
import numpy as np
from exact_psd import psd_decision, dense_w2_entries
random.seed(7)

bad = 0
amb = 0
for trial in range(300):
    d = 27
    w0 = random.uniform(0.5, 3.0)
    w1 = [random.gauss(0, 1) for _ in range(d - 1)]
    scale = 10.0 ** random.randint(-6, 6)
    w1 = [x * scale for x in w1]
    # nudge w0 toward ||w1|| to sit near the jdet=0 wall (hard regime)
    tau = sum(x * x for x in w1) ** 0.5
    if random.random() < 0.5:
        w0 = tau + tau * random.choice([1e-8, 1e-7, 1e-6, 1e-4, 1e-2]) \
            * random.choice([1, -1])
    w = [w0] + w1
    tail = 0.0
    for a in w1:
        tail = tail + a * a
    det_w = w[0] * w[0] - tail
    if random.random() < 0.2:
        det_w = det_w * random.choice([-1.0, 0.0])
    M = dense_w2_entries(w, det_w)
    a = psd_decision(M)
    ev = np.linalg.eigvalsh(np.array(M))
    tol = 1e-10 * max(abs(ev).max(), 1e-300)
    truth = 'neg' if ev[0] < -tol else ('psd' if ev[0] > tol else None)
    if truth is None:
        amb += 1
        continue
    if a != truth:
        bad += 1
        print('DISAGREE', trial, a, truth, ev[:3])
print('arrow trials bad:', bad, 'ambiguous skipped:', amb)
