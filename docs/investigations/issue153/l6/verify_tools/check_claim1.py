#!/usr/bin/env python3
"""Claim-1 independent recount from a1 chain/exact CSVs (header has unquoted commas)."""
import os, filecmp, glob

A1 = "/home/whisky/develop/evidence/issue153/l45/a1"

def load(path):
    lines = open(path).read().splitlines()
    out = []
    for l in lines[1:]:
        t = l.split(",")
        event = t[-1]; dres, gap, mu, alpha, alpha_aff = t[-2], t[-3], t[-4], t[-5], t[-6]
        rungs = ",".join(t[10:-6]) if t[4] == "" else ",".join(t[11:-6])
        base = 5 if t[4] == "" else 6
        out.append(dict(it=int(t[0]), nblocks=int(t[1]), js_le0=int(t[2]), stage_bad=int(t[3]),
                        culprit=t[4], flip=int(t[base]), bad_dumped=int(t[base+1]),
                        max_nf_w2=int(t[base+2]), kmat_nf=int(t[base+3]), kmat_max=t[base+4],
                        rungs=rungs, alpha_aff=float(alpha_aff) if alpha_aff else None,
                        alpha=float(alpha) if alpha else None,
                        mu=float(mu) if mu else None, gap=float(gap) if gap else None,
                        dres=float(dres) if dres else None, event=event))
    return out

probs = ["qcqp_ball_s2_b100000","qcqp_ball_s2_b50000","qcqp_ball_s2_b85000","qcqp_ball_s3_b100000","qcqp_ball_s2_b1000"]

for p in probs:
    rows = load(f"{A1}/{p}.r1_chain.csv")
    print(f"== {p} iters={len(rows)} (it0..it{rows[-1]['it']})")
    bad_pre = [x['it'] for x in rows[:-1] if x['js_le0']>0 or x['stage_bad']>0 or x['max_nf_w2']>0 or x['kmat_nf']>0]
    print("   pre-final iters w/ js<=0|stage_bad|W2 nf|kmat nf:", bad_pre or "NONE")
    last = rows[-1]
    print("   FINAL it=%s js_le0=%s stage_bad=%s culprit=%s max_nf_w2=%s kmat_nf=%s rungs=%s event=%s" %
          (last['it'], last['js_le0'], last['stage_bad'], last['culprit'], last['max_nf_w2'], last['kmat_nf'], last['rungs'], last['event']))
    # alpha trajectory around stall: find first alpha<1e-2
    first_stall = next((x['it'] for x in rows if x['alpha'] is not None and x['alpha']<1e-2), None)
    print("   first alpha<1e-2 at it=", first_stall, " death it=", last['it'], " gap=", last['it']-(first_stall if first_stall is not None else 0))
    print("   alphas last8:", ["%d:%.3g"%(x['it'],x['alpha'] if x['alpha'] is not None else float('nan')) for x in rows[-8:]])
    same = filecmp.cmp(f"{A1}/{p}.r1_chain.csv", f"{A1}/{p}.r2_chain.csv", shallow=False)
    same_e = filecmp.cmp(f"{A1}/{p}.r1_exact.csv", f"{A1}/{p}.r2_exact.csv", shallow=False)
    print("   r1==r2 bitwise chain/exact:", same, same_e)

print("\n== exact csv dumps ==")
for p in probs:
    for r in ("r1",):
        txt = open(f"{A1}/{p}.{r}_exact.csv").read()
        print(f"-- {p}.{r}_exact:")
        for l in txt.splitlines(): print("   ", l)
