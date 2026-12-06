#!/usr/bin/env python3
"""Item-4: verification breakdown of all Optimal runs.

Sources (read-only):
  d:  evidence/issue153/l45/d/runs/phase8.jsonl                (114 runs)
  e:  evidence/issue153/l45/e/logs/*.jsonl (gate_mode records:
      regress_generic = e-side re-verification of the same d runs,
      e2 holdout, e3 family, e4 perm, e5 suite)

Classification of every Optimal run:
  i    full-KKT verified : gate_mode == 'full' AND verified_eps (all gates
       at eps: primal feasibility, equality residuals, stationarity/dual
       residual, cone membership margins, duality identity)
  ii   primal-only      : gate_mode startswith 'primal-only' (dual KKT not
       computable from the dump layout; objective compared vs oracle)
  iii  objective-only   : no gate executed, only obj vs oracle value
  iv   unverifiable     : no verification record at all
Cross-checks: E11 vs E01 field identity in phase8 (the "E11 == E01 in all
cells" claim), family x condition x class table.
"""
import json
import collections
import os

E = '/home/whisky/develop/evidence/issue153/l45/e/logs'
D = '/home/whisky/develop/evidence/issue153/l45/d/runs/phase8.jsonl'


def load(p):
    return [json.loads(l) for l in open(p)]


def classify(r):
    gm = r.get('gate_mode')
    if gm == 'full':
        return 'i-full-kkt' if r.get('verified_eps') else 'i-failed'
    if gm and gm.startswith('primal-only'):
        return 'ii-primal-only'
    if r.get('oracle_rel') is not None:
        return 'iii-objective-only'
    return 'iv-unverifiable'


def family_of(run):
    r = run
    if r.startswith('d1_'):
        parts = r.split('_')
        prob = parts[1]            # b100k, b50k, b1k, b85k...
        cond = parts[-1]
        return ('D1-' + prob, cond)
    if r.startswith('e2_'):
        return ('holdout', r.split('_')[-1])
    if r.startswith('e3_'):
        toks = r.split('_')
        cond = toks[-1]
        fam = '_'.join(toks[1:-1])
        return (fam, cond)
    if r.startswith('e4_'):
        toks = r.split('_')
        cond = toks[-1]
        return ('perm-' + '_'.join(toks[1:-1]), cond)
    if r.startswith('e5_'):
        toks = r.split('_')
        cond = toks[-1]
        return ('suite5-' + '_'.join(toks[1:-1]), cond)
    return (r, '?')


def main():
    print('== d phase8: status and verified/verified_eps ==')
    d8 = load(D)
    opt = [r for r in d8 if r['status'] == 'Optimal']
    print(f'  n={len(d8)} optimal={len(opt)}')
    print('  verified:', collections.Counter(
        (r['verified'], r['verified_eps']) for r in opt))
    # strict-gate failures among Optimal (rd_inf > 1e-8 etc.)
    strict_fail = [r['run'] for r in opt
                   if r.get('rd_inf', 0) > 1e-8 or r.get('rp_inf', 0) > 1e-8]
    print('  eps=1e-8 strict residual failures among Optimal:', strict_fail)

    print('== E11 vs E01 field identity (d phase8) ==')
    byname = {r['run']: r for r in d8}
    pairs = 0
    diffs = []
    for name, r in byname.items():
        if name.endswith('_E11'):
            e01 = name[:-3] + '_E01'
            if e01 in byname:
                pairs += 1
                a, b = r, byname[e01]
                dif = {k: (a[k], b[k]) for k in a
                       if k != 'run' and a[k] != b.get(k)}
                if dif:
                    diffs.append((name, dif))
    print(f'  paired cells={pairs}, cells with ANY field diff={len(diffs)}')
    for n, d in diffs:
        print('   DIFF', n, {k: f'{v[0]} vs {v[1]}' for k, v in d.items()})

    print('== e gate_mode records: Optimal classification ==')
    tables = {}
    for f in ('regress_generic.jsonl', 'holdout_verify.jsonl',
              'fam_verify.jsonl', 'perm_verify.jsonl', 'e5_verify.jsonl'):
        rows = load(os.path.join(E, f))
        for r in rows:
            fam, cond = family_of(r['run'])
            key = (f.split('_')[0] if f != 'regress_generic.jsonl' else 'd',
                   fam, cond)
            tables.setdefault(key, collections.Counter())
            if r['status'] == 'Optimal':
                tables[key][classify(r)] += 1
            else:
                tables[key]['(non-optimal)'] += 1
        nopt = sum(1 for r in rows if r['status'] == 'Optimal')
        print(f'  {f}: n={len(rows)} optimal={nopt}')
    print()
    hdr = f'{"src":6} {"family":28} {"cond":5} ' \
          f'{"i-full":>6} {"ii-prim":>7} {"iii-obj":>7} {"iv-none":>7} ' \
          f'{"i-fail":>6} {"nonOpt":>6}'
    print(hdr)
    print('-' * len(hdr))
    tot = collections.Counter()
    for key in sorted(tables):
        src, fam, cond = key
        c = tables[key]
        for k in ('i-full-kkt', 'ii-primal-only', 'iii-objective-only',
                  'iv-unverifiable', 'i-failed', '(non-optimal)'):
            tot[k] += c.get(k, 0)
        print(f'{src:6} {fam:28} {cond:5} '
              f'{c.get("i-full-kkt", 0):6d} {c.get("ii-primal-only", 0):7d} '
              f'{c.get("iii-objective-only", 0):7d} '
              f'{c.get("iv-unverifiable", 0):7d} '
              f'{c.get("i-failed", 0):6d} {c.get("(non-optimal)", 0):6d}')
    print('TOTAL (Optimal runs):', dict(tot))

    print('== d-set (67 Optimal): gate_mode from e regress rerun ==')
    reg = {r['run']: r for r in load(os.path.join(E, 'regress_generic.jsonl'))}
    miss = [r['run'] for r in opt if r['run'] not in reg]
    print('  d-optimal runs without e gate record:', miss)
    cnt = collections.Counter()
    for r in opt:
        rr = reg.get(r['run'])
        if rr is None:
            cnt['iv-unverifiable'] += 1
        else:
            cnt[classify(rr)] += 1
    print(' ', dict(cnt))
    # strict-1e-8 subdivision of the i-full-kkt class (eps-gate only passes)
    strict2 = [r['run'] for r in opt if r.get('rd_inf', 0) > 1e-8]
    print(f'  of which full-kkt eps-pass but dual/stationarity residual '
          f'> 1e-8: {len(strict2)} {strict2}')


if __name__ == '__main__':
    main()
