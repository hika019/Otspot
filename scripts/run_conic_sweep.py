#!/usr/bin/env python3
"""run_conic_sweep.py — SOCP/QCQP 規模 sweep を 1 コマンドで (issue 132)。

measure_report.py 流儀の JSONL + CSV + md 表を出力する独立ランナー
(bench_parallel.sh / Measure MVP workflow は使わない・変えない)。

流れ:
  1. gen_conic_bench.py を起動して suite (CBF + オラクル manifest) を生成
     (--skip-generate で既存 suite の再 solve 可)。生成失敗時は古い manifest に戻らず停止する。
  2. 各問題を measure_solve.py 経由 (systemd scope + 外部 timeout) で
     solve_cbf 実行。--jobs 並列 (既定 4)、--timeout は solver 外側の
     実時間上限 → 超過は EXTERNAL_TIMEOUT として記録 (クラッシュ/OOM と区別)
  3. JSONL 1 問題 1 行 (未計測は null — ゼロ埋めしない)、CSV、md 表、
     CROSSCHECK サマリ (生成規模別・家族別の一致/FAIL 内訳) を書く

判定 (conic_harness.classify、バグフロンティア 6 状態に寄せる):
  OK / OBJ_MISMATCH / NO_OPT_PROOF / NON_CONVERGED / SOLVER_TIMEOUT /
  SOLVER_INFEASIBLE / PARSE_ERROR / UNSUPPORTED / EXTERNAL_TIMEOUT /
  MEMCG_OOM / CRASH / KILLED_UNKNOWN / MISSING_RUN / NO_ORACLE
  (NO_ORACLE = Optimal だがオラクル値欠損で比較不能のみ。solver 失敗は
  評価不備と分離して分類し、両方あれば評価不備の exit 2 を優先。オラクル有無の開示は
  JSONL の oracle_used フィールド)

Usage:
  python3 scripts/run_conic_sweep.py --suite-root data/conic_bench \
      --run-root bench_results/conic_sweep --jsonl bench_results/conic.jsonl \
      --scales 1000,10000,100000 --seeds 1,2 --jobs 4 --timeout 120
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import hashlib
import itertools
import json
import math
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conic_harness import (classify, default_binary, binary_provenance,
                           parse_runner_args, solve_one)  # noqa: E402

from gen_conic_bench import FAMILIES, parse_positive_int_list  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def prepare(args, suite, mode):
    scales = parse_positive_int_list(args.scales, "scales")
    seeds = parse_positive_int_list(args.seeds, "seeds")
    fams = [f.strip() for f in args.families.split(",")]
    if set(fams) - FAMILIES.keys() or any(len(x) != len(set(x)) for x in (scales, seeds, fams)):
        raise ValueError("unknown family or duplicate family/scale/seed")
    requested = set(itertools.product(fams, scales, seeds))
    oracle_limit = getattr(args, "oracle_time_limit", 180.)
    if not (0 < float(args.eps) < 1 and args.jobs > 0
            and 0 < args.timeout < math.inf and 0 < oracle_limit < math.inf):
        raise ValueError("invalid eps, jobs or time limit")
    if not args.skip_generate:
        gen = [sys.executable, str(HERE / "gen_conic_bench.py"),
               "--out", str(suite), "--scales", args.scales,
               "--seeds", args.seeds, "--families", args.families,
               "--oracle-time-limit", str(oracle_limit)]
        if mode != "smoke":
            gen.append("--full-grid")
        subprocess.run(gen, check=True)
    manifest = json.loads((suite / "manifest.json").read_text())
    if manifest.get("failed_generation"):
        raise ValueError(f"generation failures: {manifest['failed_generation']}")
    cross = manifest["crosscheck"]
    tolerances = (args.obj_tol_rel, args.obj_tol_abs, cross["tol_rel"], cross["tol_abs"])
    if not all(0 <= x < 1 for x in tolerances):
        raise ValueError("invalid objective tolerance")
    tol_rel = max(args.obj_tol_rel, cross["tol_rel"])
    tol_abs = max(args.obj_tol_abs, cross["tol_abs"])
    if mode == "strict" and (tol_rel > 1e-4 or tol_abs > 1e-7):
        raise ValueError("strict objective tolerances exceed generator contract")

    seen, names, digests = set(), set(), set()
    problems = []
    for p in manifest["problems"]:
        key = (p["family"], p["scale"], p["seed"])
        if key not in requested:
            continue
        name = p["problem"]
        path = (suite / p["file"]).resolve()
        if (key in seen or name in names or path.parent != suite.resolve()
                or path.name != f"{name}.cbf" or not path.is_file()):
            raise ValueError(f"duplicate or invalid input: {key} {name}")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if mode == "strict" and (not p.get("sha256") or sha in digests):
            raise ValueError(f"missing or duplicate CBF digest: {name}")
        if p.get("sha256", sha) != sha:
            raise ValueError(f"CBF hash mismatch: {name}")
        seen.add(key)
        names.add(name)
        digests.add(sha)
        problems.append(dict(p, sha256=sha))
    if not seen or (mode != "smoke" and requested - seen):
        raise ValueError(f"incomplete grid: missing {sorted(requested - seen)}")
    return problems, len(requested), tol_rel, tol_abs


def cmd_run(args: argparse.Namespace) -> int:
    mode = getattr(args, "mode", "smoke")
    verify = mode == "strict" or getattr(args, "verify_certificate", False)
    suite = Path(args.suite_root)
    run_root = Path(args.run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    try:
        problems, requested, tol_rel, tol_abs = prepare(args, suite, mode)
        if mode == "crosscheck" and not verify:
            for p in problems:
                out = run_root / p["problem"]
                if any((out / f).exists() for f in ("run.env", "stdout.log")):
                    raise ValueError(f"existing measurements in {out}, use a fresh --run-root")
    except (OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"[sweep] invalid or incomplete suite: {exc}", file=sys.stderr)
        return 2
    binary = Path(args.binary) if args.binary else default_binary()
    if not binary.is_file():
        print(f"[sweep] solve_cbf binary not found: {binary}", file=sys.stderr)
        return 2
    prov = binary_provenance(binary, REPO)
    print(f"[sweep] {len(problems)} problems; binary={prov['path']} "
          f"sha256={str(prov['sha256'])[:12]}…")
    measure_solve = HERE / "measure_solve.py"

    def run_one(p: dict) -> dict:
        rec = solve_one(name=p["problem"], cbf=suite / p["file"],
                        binary=binary, measure_solve=measure_solve,
                        run_root=run_root, unit_prefix="cnsweep",
                        mem_max=args.mem_max, ext_timeout=args.timeout,
                        eps=args.eps, verify_certificate=verify)
        oracle = p.get("objective")
        status = p.get("oracle_status")
        if (type(oracle) not in (float, int) or not math.isfinite(oracle)
                or (mode != "smoke" and status not in ("optimal", "analytic"))):
            oracle = None
        rec.update({"problem": p["problem"], "family": p["family"],
                    "scale": p["scale"], "seed": p["seed"], "sha256": p["sha256"],
                    "nnz": p["nnz"], "n_vars": p["n_vars"],
                    "n_con_rows": p.get("n_con_rows"), "n_cones": p.get("n_cones"),
                    "known_objective": oracle, "oracle_used": oracle is not None,
                    "oracle_status": status, "oracle_solve_s": p.get("oracle_solve_s")})
        errors = []
        if mode != "smoke" and oracle is None:
            errors.append(f"no reliable oracle ({status})")
        if rec["run_class"] == "MISSING_RUN":
            errors.append("missing measurement")
        if verify and rec["run_class"] == "OK" and rec["solver_status"] == "Optimal":
            cert = rec.get("certificate") or {}
            if (type(cert.get("verified")) is not bool or cert.get("eps") != float(args.eps)
                    or not cert.get("metrics", {}).get("solved")):
                errors.append("unverified: " + str(cert.get("reason", "missing certificate")))
                rec["certificate"] = dict(cert, verified=False)
        cls, rel = classify(rec, oracle, tol_rel, tol_abs)
        rec["evaluation_errors"] = errors
        rec["result"] = cls
        rec["obj_rel_err"] = rel
        print(f"[sweep] {p['problem']}: result={cls} "
              f"run_class={rec['run_class']} status={rec['solver_status']} "
              f"rel_err={'n/a' if rel is None else f'{rel:.2e}'}",
              file=sys.stderr)
        return rec

    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        records = list(pool.map(run_one, problems))
    total_s = time.perf_counter() - t0

    incomplete = sum(bool(r["evaluation_errors"]) for r in records)
    failed = sum(r["result"] not in ("OK", "NO_ORACLE") for r in records)
    exit_code = 2 if incomplete and mode != "smoke" else int(failed > 0)
    header = {
        "requested": requested, "executed": len(records),
        "evaluation_errors": incomplete, "exit_code": exit_code,
        "generated_by": "scripts/run_conic_sweep.py (issue 132)",
        "measure_contract": "v2 (issue 156): 終了後 sleep なし wall / メモリ指標分離 "
                            "(cgroup charge peak vs process maxrss) / 証拠階層 OOM 分類",
        "binary": prov, "binary_provenance_note":
            "sha256 は実行ファイル、repo_commit は計測時の作業ツリーの HEAD を示す。",
        "options": {"mode": mode, "eps": args.eps, "verify_certificate": verify,
                    "ext_timeout_s": args.timeout,
                    "jobs": args.jobs, "mem_max": args.mem_max,
                    "obj_tol_rel": tol_rel, "obj_tol_abs": tol_abs},
        "total_wall_s": round(total_s, 1),
    }
    jsonl = Path(args.jsonl)
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    with jsonl.open("w") as f:
        f.write(json.dumps({"_meta": header}, ensure_ascii=False) + "\n")
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=not verify) + "\n")

    csv_path = Path(args.csv)
    # メモリ 2 指標は分離列 (issue 156 計測契約 v2)。peak_rss_bytes なる
    # 混合 max 列は v2 では生成しない (process_* が RSS 高水位、
    # cgroup_memory_peak が charge 高水位で物理量が異なる)。
    cols = ["problem", "family", "scale", "seed", "nnz", "result",
            "run_class", "solver_status", "obj_rel_err", "objective",
            "known_objective", "solver_iters", "wall_ms",
            "process_maxrss_bytes", "cgroup_memory_peak_bytes"]
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in records:
            w.writerow([r["problem"], r["family"], r["scale"], r["seed"],
                        r["nnz"], r["result"], r["run_class"],
                        r["solver_status"],
                        None if r["obj_rel_err"] is None
                        else f"{r['obj_rel_err']:.3e}",
                        r.get("objective"), r["known_objective"],
                        r["solver_iters"], r["wall_ms"],
                        r["process_maxrss_bytes"],
                        r["cgroup_memory_peak_bytes"]])

    # サマリ: 分類別・family×scale 別の内訳 (CROSSCHECK 一致率の一次証跡)。
    by_class: dict[str, int] = {}
    grid: dict[tuple, dict] = {}
    fails = []
    for r in records:
        by_class[r["result"]] = by_class.get(r["result"], 0) + 1
        g = grid.setdefault((r["family"], r["scale"]), {"n": 0, "ok": 0})
        g["n"] += 1
        g["ok"] += (r["result"] == "OK")
        if r["result"] != "OK":
            reason = "; ".join(r["evaluation_errors"]) or (
                r.get("certificate", {}).get("reason") if r["result"] == "CERTIFICATE_FAILED"
                else r["solver_status"])
            fails.append(f"- {r['problem']}: {r['result']} ({reason}) sha256={r['sha256']}")
    lines = [f"# conic sweep summary ({total_s:.1f}s wall, jobs={args.jobs})",
             "", f"- mode={mode} exit={exit_code} 評価不備={incomplete} 実行={len(records)}/{requested}  binary: {prov['path']}"
             f" sha256={str(prov['sha256'])[:12]}…",
             f"- 許容差: rel {tol_rel:.1e} / abs {tol_abs:.1e} (manifest 開示値と大きい側)",
             "", "| family | scale | n | OK | OK率 |", "|---|---|---|---|---|"]
    for (fam, sc) in sorted(grid):
        g = grid[(fam, sc)]
        lines.append(f"| {fam} | {sc} | {g['n']} | {g['ok']} | "
                     f"{100.0 * g['ok'] / g['n']:.0f}% |")
    lines += ["", "分類内訳: " + json.dumps(by_class, ensure_ascii=False),
              "", "FAIL/注意一覧 (OK 以外):"]
    lines += fails or ["- (なし)"]
    table = "\n".join(lines) + "\n"
    if args.table_out:
        Path(args.table_out).write_text(table)
    print(table)
    print(f"JSONL: {jsonl}\nCSV: {csv_path}")
    return exit_code


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "crosscheck", "strict"), default="smoke",
                    help="crosscheck requires a complete grid and oracle; strict also verifies KKT")
    ap.add_argument("--oracle-time-limit", type=float, default=180.)
    ap.add_argument("--suite-root", default="data/conic_bench")
    ap.add_argument("--run-root", default="bench_results/conic_sweep_run")
    ap.add_argument("--jsonl", default="bench_results/conic_sweep.jsonl")
    ap.add_argument("--csv", default="bench_results/conic_sweep.csv")
    ap.add_argument("--table-out", default="bench_results/conic_sweep.md")
    ap.add_argument("--scales", default="1000,10000,100000")
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--families",
                    default="socp_ball,socp_portfolio,qcqp_ball,qcqp_portfolio")
    ap.add_argument("--jobs", type=int, default=4,
                    help="solve 並列度 (conic IPM は単一スレッド前提)")
    ap.add_argument("--timeout", type=float, default=120.0,
                    help="1 問題の外部実時間上限 (超過は EXTERNAL_TIMEOUT)")
    ap.add_argument("--eps", default="1e-6")
    ap.add_argument("--mem-max", default="12G")
    ap.add_argument("--binary", default=None)
    ap.add_argument("--obj-tol-rel", type=float, default=1e-5)
    ap.add_argument("--obj-tol-abs", type=float, default=1e-8)
    ap.add_argument("--skip-generate", action="store_true")
    return cmd_run(parse_runner_args(ap))


if __name__ == "__main__":
    sys.exit(main())
