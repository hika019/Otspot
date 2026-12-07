import sys, random; sys.path.insert(0,'scripts')
import numpy as np
from exact_psd import psd_decision
random.seed(1)
bad=0; amb=0
for trial in range(600):
    n=random.choice([2,3,4,5])
    A=np.random.randn(n,n)
    s=10.0**random.randint(-12,2)
    M=(A+A.T)/2*s
    M=[[float(x) for x in row] for row in M]
    ev=np.linalg.eigvalsh(np.array(M))
    tol=1e-9*max(1.0,np.abs(ev).max())
    if ev[0] < -tol: truth='neg'
    elif ev[0] > tol: truth='psd'
    else: amb+=1; continue
    dec=psd_decision(M)
    if (dec=='neg') != (truth=='neg'):
        bad+=1; print('DISAGREE',truth,dec,ev)
print('bad',bad,'ambiguous_skipped',amb)
# structured degenerate cases
cases=[
 ('zero-eig PSD', [[1.0,1.0],[1.0,1.0]]),
 ('zero-eig PSD3', [[1.0,0.0,0.0],[0.0,0.0,0.0],[0.0,0.0,1.0]]),
 ('zero pivot coupling', [[0.0,1.0],[1.0,0.0]]),
 ('tiny', [[1e-9,0.0],[0.0,2e-9]]),
 ('near arrow', [[2.0,3.0,0.0],[3.0,5.0,0.0],[0.0,0.0,-1.0]]),
]
for name,M in cases:
    print(name, psd_decision(M))
