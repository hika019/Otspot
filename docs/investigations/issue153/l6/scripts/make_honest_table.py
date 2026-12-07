#!/usr/bin/env python3
"""受入再集計 honest 表生成 (issue #153 §3-2)。

acceptance_verify.py の JSONL (d + e fam/holdout/perm/e5) を集め、
family × 条件 × eps 行で
  Optimal / full_kkt / primal_only / oracle_missing / fail
を数え、診断期ゲート判定 (phase8 / *_verify.jsonl の verified_eps,
verified) と同じレコード名で突合し、**ゲート変更による判定差分**を
列に持つ CSV + JSON を出す。

「完全検証合格」の定義は full_kkt のみ (primal_only / oracle_missing /
fail は数に入れない)。diag 側の対応数は verified_eps (宽松 eps tier) と
verified (strict 1e-8 tier) の両方を併記する。

Usage: make_honest_table.py TABLES_DIR OUT_CSV OUT_JSON
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

GROUPS = {
    "accept_d.jsonl": "D (qcqp_ball 2x2 + extra)",
    "accept_e_fam.jsonl": "E fam",
    "accept_e_holdout.jsonl": "E holdout",
    "accept_e_perm.jsonl": "E perm",
    "accept_e_e5.jsonl": "E e5 (q153 suite)",
}
DIAG_FILES = [
    "/home/whisky/develop/evidence/issue153/l45/d/runs/phase8.jsonl",
    "/home/whisky/develop/evidence/issue153/l45/e/logs/fam_verify.jsonl",
    "/home/whisky/develop/evidence/issue153/l45/e/logs/holdout_verify.jsonl",
    "/home/whisky/develop/evidence/issue153/l45/e/logs/perm_verify.jsonl",
    "/home/whisky/develop/evidence/issue153/l45/e/logs/e5_verify.jsonl",
]


def load_diag():
    diag = {}
    for f in DIAG_FILES:
        p = Path(f)
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            r = json.loads(line)
            diag[r["run"]] = {"verified_eps": r.get("verified_eps"),
                              "verified_strict": r.get("verified")}
    return diag


def main():
    tables = Path(sys.argv[1])
    out_csv = Path(sys.argv[2])
    out_json = Path(sys.argv[3])
    diag = load_diag()
    rows = []
    per_run = []
    for fname, group in GROUPS.items():
        p = tables / fname
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if r["status"] != "Optimal":
                continue
            d = diag.get(r["run"], {})
            key = (group, r.get("family", "?"), r.get("cond", "?"),
                   r.get("eps", 1e-6))
            rows.append({
                "group": group, "family": key[1], "cond": key[2],
                "eps": key[3], "run": r["run"],
                "verdict": r.get("verdict", "?"),
                "gate_mode": r.get("gate_mode", ""),
                "max_ratio": max(
                    (v for k, v in (r.get("acceptance_ratios") or
                                    {}).items()
                     if k.endswith("_ratio")), default=None),
                "diag_eps_tier": d.get("verified_eps"),
                "diag_strict_tier": d.get("verified_strict"),
                "replica_eps": r.get("diag_verified_eps_replica"),
                "replica_strict": r.get("diag_verified_strict_replica"),
                "fail_reasons": "|".join(r.get("fail_reasons", [])),
            })
    agg = defaultdict(lambda: defaultdict(int))
    for r in rows:
        k = (r["group"], r["family"], r["cond"], f"{r['eps']:.0e}")
        a = agg[k]
        a["optimal"] += 1
        a[r["verdict"]] += 1
        a["diag_eps_pass"] += int(bool(r["diag_eps_tier"]))
        a["diag_strict_pass"] += int(bool(r["diag_strict_tier"]))
        if r["verdict"] not in ("full_kkt",) and r["diag_eps_tier"]:
            a["downgraded_vs_diag"] += 1
        if r["verdict"] == "full_kkt" and not r["diag_eps_tier"]:
            a["upgraded_vs_diag"] += 1
    with out_csv.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "family", "cond", "eps", "optimal",
                    "full_kkt", "primal_only", "oracle_missing", "fail",
                    "diag_eps_pass", "diag_strict_pass",
                    "downgraded_vs_diag", "upgraded_vs_diag"])
        for k in sorted(agg):
            a = agg[k]
            w.writerow(list(k) + [
                a["optimal"], a["full_kkt"], a["primal_only"],
                a["oracle_missing"], a["fail"],
                a["diag_eps_pass"], a["diag_strict_pass"],
                a["downgraded_vs_diag"], a["upgraded_vs_diag"]])
    tot = defaultdict(int)
    for a in agg.values():
        for k, v in a.items():
            tot[k] += v
    out_json.write_text(json.dumps({
        "gate": "acceptance: production-form pres/dres/gap <= 2*eps; "
                "cone margin >= -2*eps*scale; oracle rel <= 1e-5",
        "full_kkt_definition": "full_kkt only (primal_only / oracle_missing"
                               " / fail excluded)",
        "totals": dict(tot),
        "rows": [list(k) + [dict(v)] for k, v in sorted(
            agg.items(), key=lambda kv: list(map(str, kv[0])))],
    }, ensure_ascii=False, indent=1) + "\n")
    per_run_p = out_csv.with_name("accept_per_run.csv")
    with per_run_p.open("w", newline="") as fh:
        keys = ["group", "family", "cond", "eps", "run", "verdict",
                "gate_mode", "max_ratio", "diag_eps_tier",
                "diag_strict_tier", "replica_eps", "replica_strict",
                "fail_reasons"]
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})
    print("totals:", dict(tot))
    print("wrote", out_csv, out_json, per_run_p)


if __name__ == "__main__":
    main()
