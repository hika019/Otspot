#!/usr/bin/env python3
"""L4-A1 offline chain analysis (issue #153).

For one problem run directory (blocks.jsonl / iters.jsonl / events.jsonl /
trace.log produced by run_a1.sh):

  * re-evaluates the Jordan determinants of every bit-dumped SOC block in
    EXACT arithmetic (Fraction over the recovered f64 bit patterns) and
    classifies the f64 evaluation: ok / zero-clamp (f64==0, exact>0) /
    sign-flip (f64<0, exact>0) / true-nonpositive (exact<=0);
  * re-derives the whole NT chain at 60 decimal digits from the same bits
    (sbar, gamma, wbar, eta, det_w, W^2 min eigenvalue) to separate
    "mathematically broken state" from "f64 evaluation artifact";
  * joins the per-iteration scalar progress (iters.jsonl), the ladder rung
    outcomes / KKT materialization finiteness (trace.log) and the terminal
    event (events.jsonl) into the problem x iteration CAUSAL CHAIN table.

Usage: a1_chain.py RUN_DIR OUT_CSV_PREFIX
Writes: OUT_CSV_PREFIX_chain.csv, OUT_CSV_PREFIX_exact.csv
"""
import json
import re
import struct
import sys
from fractions import Fraction
from pathlib import Path

from mpmath import mp, mpf

mp.dps = 60


def bits_to_f64(hexs):
    return [struct.unpack(">d", bytes.fromhex(h))[0] for h in hexs.split()]


def bits_to_frac(hexs):
    return [Fraction(struct.unpack(">d", bytes.fromhex(h))[0]) for h in hexs.split()]


def exact_jdet(fr):
    js = fr[0] * fr[0]
    for x in fr[1:]:
        js -= x * x
    return js


def mp_nt_chain(s, z):
    """NT chain from the dumped f64s evaluated at 60 digits."""
    ss = mpf(s[0]) ** 2
    for x in s[1:]:
        ss -= mpf(x) ** 2
    zz = mpf(z[0]) ** 2
    for x in z[1:]:
        zz -= mpf(x) ** 2
    if ss <= 0 or zz <= 0:
        return dict(ss=ss, zz=zz, det_w=mpf("nan"), w2_min_eig=mpf("nan"),
                    eta=mpf("nan"))
    ssr = mp.sqrt(ss)
    zzr = mp.sqrt(zz)
    dot = mpf(0)
    for a, b in zip(s, z):
        dot += (mpf(a) / ssr) * (mpf(b) / zzr)
    gamma = mp.sqrt((1 + dot) / 2)
    wbar = [
        (mpf(s[0]) / ssr + mpf(z[0]) / zzr) / (2 * gamma),
    ] + [
        (mpf(s[k]) / ssr - mpf(z[k]) / zzr) / (2 * gamma) for k in range(1, len(s))
    ]
    eta = mp.nthroot(ss / zz, 4)
    w = [c * eta for c in wbar]
    det_w = w[0] * w[0]
    for x in w[1:]:
        det_w -= x * x
    a = w[0] * w[0] + sum(x * x for x in w[1:])
    disc = a * a - det_w * det_w
    min_eig = a - mp.sqrt(disc) if disc >= 0 else mpf("nan")
    return dict(ss=ss, zz=zz, det_w=det_w, w2_min_eig=min_eig, eta=eta)


def parse_trace(path):
    """Group trace lines by iteration. Lines of one iteration: gate order is
    factorize (kdiff/kmat/rung...) then `it=` record, so rows are attributed
    to the iteration of the FOLLOWING `it=` line; a trailing group with no
    `it=` line belongs to the terminating iteration."""
    rows = []
    rung_groups = []
    kmats = {}
    cur_rungs = []
    cur_kmat = None
    iters = {}
    blame = {}
    for ln in Path(path).read_text(errors="replace").splitlines():
        if ln.startswith("[q153m-rung]"):
            d = dict(re.findall(r"(\w+)=(\S+)", ln))
            cur_rungs.append(d)
        elif ln.startswith("[q153m-kmat]"):
            d = dict(re.findall(r"(\w+)=([\S]+)", ln))
            cur_kmat = d
        elif "[q153m] it=" in ln:
            it = int(re.search(r"it=(\d+)", ln).group(1))
            iters[it] = ln
            rung_groups.append((it, cur_rungs, cur_kmat))
            blame.setdefault(it, None)
            cur_rungs, cur_kmat = [], None
        elif ln.startswith("[q153m-blame]"):
            it = int(re.search(r"it=(\d+)", ln).group(1))
            m = re.search(r"side=s winner=kind(\d+):idx(\d+)", ln)
            blame[it] = (int(m.group(1)), int(m.group(2))) if m else None
        elif ln.startswith("[q153m] BREAK"):
            it = int(re.search(r"it=(\d+)", ln).group(1))
            rung_groups.append((it, cur_rungs, cur_kmat))
            cur_rungs, cur_kmat = [], None
    if cur_rungs or cur_kmat:
        rung_groups.append((None, cur_rungs, cur_kmat))
    return iters, blame, rung_groups


def main():
    run_dir = Path(sys.argv[1])
    prefix = sys.argv[2]
    blocks = [json.loads(l) for l in (run_dir / "blocks.jsonl").read_text().splitlines()]
    iters_j = {}
    for l in (run_dir / "iters.jsonl").read_text().splitlines():
        d = json.loads(l)
        iters_j[d["it"]] = d
    events = []
    ev_path = run_dir / "events.jsonl"
    if ev_path.exists():
        events = [json.loads(l) for l in ev_path.read_text().splitlines()]
    trace = run_dir / "trace.log"
    iters_t, blame, rung_groups = parse_trace(trace) if trace.exists() else ({}, {}, [])
    rung_by_it = {}
    for it, rungs, kmat in rung_groups:
        key = it if it is not None else "death"
        rung_by_it[key] = (rungs, kmat)

    # ---- exact re-evaluation of dumped blocks ----
    exact_rows = []
    for b in blocks:
        if not b.get("sel") or "s_bits" not in b:
            continue
        fr_s = bits_to_frac(b["s_bits"])
        js = exact_jdet(fr_s)
        fr_z = bits_to_frac(b["z_bits"])
        jz = exact_jdet(fr_z)
        f64_js = float(b["js"])
        if js > 0:
            cls = "ok" if f64_js > 0 else ("zero-clamp" if f64_js == 0 else "sign-flip")
        else:
            cls = "true-nonpositive"
        if cls != "ok" or b["stage"] > 0:
            s = bits_to_f64(b["s_bits"])
            z = bits_to_f64(b["z_bits"])
            ch = mp_nt_chain(s, z)
            exact_rows.append(dict(
                prob=run_dir.name if not run_dir.name.startswith("r") else run_dir.parent.name,
                it=b["it"], bi=b["bi"], cls=cls, stage=b["stage"],
                f64_js=f64_js, exact_js=float(js), f64_jz=float(b["jz"]), exact_jz=float(jz),
                exact_det_w=float(ch["det_w"]), f64_det_w=float(b["det_w"]),
                exact_w2_min_eig=float(ch["w2_min_eig"]),
                n_nonfin_w2=b["n_nonfin_w2"], n_w2=b["n_w2"],
                relerr_js=float((mpf(f64_js) - mpf(float(js))) / mpf(float(js))) if js != 0 else float("nan"),
            ))
    with open(f"{prefix}_exact.csv", "w") as fh:
        cols = list(exact_rows[0].keys()) if exact_rows else ["prob"]
        fh.write(",".join(cols) + "\n")
        for r in exact_rows:
            fh.write(",".join(str(r[c]) for c in cols) + "\n")

    # ---- chain table ----
    death_it = events[0]["it"] if events else None
    death_kind = events[0]["kind"] if events else ""
    its = sorted(set(list(iters_j.keys()) + [b["it"] for b in blocks] + list(iters_t.keys())))
    dumped_by_it = {}
    for b in blocks:
        if b.get("sel"):
            dumped_by_it.setdefault(b["it"], set()).add(b["bi"])
    with open(f"{prefix}_chain.csv", "w") as fh:
        fh.write("it,nblocks,n_js_le0,n_stage_bad,culprit_s(stage,nf_w2),"
                 "n_flip_dumped,n_bad_dumped,max_nf_w2,kmat_nonfinite,kmat_maxabs,"
                 "rungs(ladder,outs),alpha_aff,alpha,mu,gap,dres,event\n")
        for it in its:
            bl = [b for b in blocks if b["it"] == it]
            if not bl:
                continue
            n_le0 = sum(1 for b in bl if b["js"] <= 0)
            bad = [b for b in bl if b["stage"] > 0]
            culpr = blame.get(it)
            cinfo = ""
            if culpr and culpr[0] == 1:
                cb = next((b for b in bl if b["bi"] == culpr[1]), None)
                if cb:
                    cinfo = f"blk{culpr[1]}(stage{cb['stage']},{cb['n_nonfin_w2']}/{cb['n_w2']}nf)"
            dumped = dumped_by_it.get(it, set())
            flip = 0
            nbad = 0
            for b in bl:
                if b["bi"] not in dumped:
                    continue
                fr = bits_to_frac(b["s_bits"])
                js = exact_jdet(fr)
                if js > 0 and b["js"] <= 0:
                    flip += 1
                if b["stage"] > 0:
                    nbad += 1
            maxnf = max(b["n_nonfin_w2"] for b in bl)
            rungs, kmat = rung_by_it.get(it, ([], None))
            if kmat is None:
                rungs, kmat = rung_by_it.get("death", ([], None)) if it == death_it else ([], None)
            outs = ",".join(sorted(set(r.get("outcome", "?").split("-")[0] for r in rungs))) if rungs else ""
            lad = next((r.get("path", "") for r in reversed(rungs) if r.get("outcome") == "ok"), "") if rungs else ""
            ij = iters_j.get(it, {})
            ev = death_kind if (death_it is not None and it == death_it) else ""
            kv = kmat or {}
            fh.write(f"{it},{len(bl)},{n_le0},{len(bad)},{cinfo},{flip},{nbad},{maxnf},"
                     f"{kv.get('nonfinite','')},{kv.get('maxabs','')},{lad}:{outs},"
                     f"{ij.get('alpha_aff','')},{ij.get('alpha','')},"
                     f"{ij.get('mu','')},{ij.get('gap','')},{ij.get('dres','')},{ev}\n")
    print(f"== {run_dir}")
    print(open(f"{prefix}_chain.csv").read())
    if exact_rows:
        print("exact non-ok rows:")
        for r in exact_rows:
            print(r)
    print("events:", events)


if __name__ == "__main__":
    main()
