#!/usr/bin/env python3
"""run_conic_sweep.py — SOCP/QCQP 規模 sweep を 1 コマンドで (issue 132)。

measure_report.py 流儀の JSONL + CSV + md 表を出力する独立ランナー
(bench_parallel.sh / Measure MVP workflow は使わない・変えない)。

流れ:
  1. gen_conic_bench.py を起動して suite (CBF + オラクル manifest) を生成
     (--skip-generate で既存 suite の再 solve 可)。generator rc!=0 は
     握り潰さない: manifest が要求の family/scale/seed 集合を完全カバー
     しない限り即 exit 1 (PR#151 P2-5 — 旧 manifest 流用の green exit 禁止)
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
  オラクル欠損でも上の失敗分類として exit 1 を返す。オラクル有無の開示は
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
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conic_harness import (classify, default_binary, binary_provenance,
                           parse_runner_args, solve_one)  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def manifest_covers_request(manifest: dict, scales: set, seeds: set,
                            fams: set) -> tuple[bool, str]:
    """generator 失敗時に旧 manifest の続行を許すか (PR#151 P2-5)。

    要求した family×scale×seed 組合せを manifest が完全カバーし、
    failed_generation が空で、本生成器が書いた manifest のときだけ続行可。
    綴り誤りの --families のように generator が manifest を更新せずに
    終了したケースは要求集合と不一致になり必ず fail (旧 manifest で
    0 問 green exit を許さない)。scale >= 10^6 は生成器の規定どおり
    smoke 1 問のみ (同一 scale の存在のみ要求)。
    """
    if not str(manifest.get("generated_by", "")).startswith(
            "scripts/gen_conic_bench.py"):
        return False, f"generated_by={manifest.get('generated_by')!r}"
    if manifest.get("failed_generation"):
        return False, f"failed_generation={manifest['failed_generation']}"
    probs = manifest.get("problems", [])
    for sc in sorted(scales):
        sub = [p for p in probs if p["scale"] == sc]
        if sc >= 1_000_000:
            if not sub:
                return False, f"scale {sc}: manifest に 0 問"
            continue
        got_f = {p["family"] for p in sub}
        got_s = {p["seed"] for p in sub}
        if got_f != fams or got_s != seeds:
            return False, (f"scale {sc}: manifest families={sorted(got_f)} "
                           f"seeds={sorted(got_s)} / 要求 "
                           f"families={sorted(fams)} seeds={sorted(seeds)}")
    return True, ""


def cmd_run(args: argparse.Namespace) -> int:
    verify = getattr(args, "verify_certificate", False)
    suite = Path(args.suite_root)
    run_root = Path(args.run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    scales = {int(float(s)) for s in args.scales.split(",")}
    seeds = {int(s) for s in args.seeds.split(",")}
    fams = {f.strip() for f in args.families.split(",")}
    gen_rc = 0
    if not args.skip_generate:
        gen = [sys.executable, str(HERE / "gen_conic_bench.py"),
               "--out", str(suite), "--scales", args.scales,
               "--seeds", args.seeds, "--families", args.families]
        gen_rc = subprocess.run(gen).returncode
    mpath = suite / "manifest.json"
    if not mpath.exists():
        print(f"[sweep] no manifest at {mpath}", file=sys.stderr)
        return 2
    manifest = json.loads(mpath.read_text())
    if gen_rc != 0:
        # P2-5: 生成失敗を「旧 manifest で続行」で green にしない。
        # 続行は manifest が要求集合を完全カバーする場合のみ (不一致は即 fail)。
        ok, why = manifest_covers_request(manifest, scales, seeds, fams)
        if not ok:
            print(f"[sweep] generator failed (rc={gen_rc}) and manifest "
                  f"does not cover the request: {why}", file=sys.stderr)
            return 1
        print(f"[sweep] generator rc={gen_rc}; manifest fully covers the "
              f"requested family/scale/seed set — continuing",
              file=sys.stderr)
    tol_rel = max(args.obj_tol_rel, manifest["crosscheck"]["tol_rel"])
    tol_abs = max(args.obj_tol_abs, manifest["crosscheck"]["tol_abs"])
    binary = Path(args.binary) if args.binary else default_binary()
    if not binary.exists():
        print(f"[sweep] solve_cbf binary not found: {binary}", file=sys.stderr)
        return 2
    prov = binary_provenance(binary, REPO)
    problems = manifest["problems"]
    problems = [p for p in problems
                if p["scale"] in scales and p["seed"] in seeds
                and p["family"] in fams]
    if verify and not problems:
        print("[sweep] no problems selected for certificate verification", file=sys.stderr)
        return 2
    print(f"[sweep] {len(problems)} problems; binary={prov['path']} "
          f"sha256={str(prov['sha256'])[:12]}…")
    measure_solve = HERE / "measure_solve.py"

    def run_one(p: dict) -> dict:
        rec = solve_one(name=p["problem"], cbf=suite / p["file"],
                        binary=binary, measure_solve=measure_solve,
                        run_root=run_root, unit_prefix="cnsweep",
                        mem_max=args.mem_max, ext_timeout=args.timeout,
                        eps=args.eps, verify_certificate=verify)
        rec.update({"problem": p["problem"], "family": p["family"],
                    "scale": p["scale"], "seed": p["seed"],
                    "nnz": p["nnz"], "n_vars": p["n_vars"],
                    "known_objective": p["objective"],
                    # オラクル有無は分類と独立な開示フィールド (P2-2)。
                    # 欠損時の「比較不能」は result=NO_ORACLE に載るが、
                    # solver 失敗が NO_ORACLE に化けることはない。
                    "oracle_used": p["objective"] is not None,
                    "oracle_status": p["oracle_status"]})
        cls, rel = classify(rec, p["objective"], tol_rel, tol_abs)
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

    header = {
        "generated_by": "scripts/run_conic_sweep.py (issue 132)",
        "measure_contract": "v2 (issue 156): 終了後 sleep なし wall / メモリ指標分離 "
                            "(cgroup charge peak vs process maxrss) / 証拠階層 OOM 分類",
        "binary": prov, "binary_provenance_note":
            "sha256 は実行ファイル、repo_commit は計測時の作業ツリーの HEAD を示す。",
        "options": {"eps": args.eps, "verify_certificate": verify,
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
        if r["result"] not in ("OK", "NO_ORACLE"):
            fails.append((r["problem"], r["result"]))
    lines = [f"# conic sweep summary ({total_s:.1f}s wall, jobs={args.jobs})",
             "", f"- 問題数: {len(records)}  binary: {prov['path']}"
             f" sha256={str(prov['sha256'])[:12]}…",
             f"- 許容差: rel {tol_rel:.1e} / abs {tol_abs:.1e} (manifest 開示値と大きい側)",
             "", "| family | scale | n | OK | OK率 |", "|---|---|---|---|---|"]
    for (fam, sc) in sorted(grid):
        g = grid[(fam, sc)]
        lines.append(f"| {fam} | {sc} | {g['n']} | {g['ok']} | "
                     f"{100.0 * g['ok'] / g['n']:.0f}% |")
    lines += ["", "分類内訳: " + json.dumps(by_class, ensure_ascii=False),
              "", "FAIL/注意一覧 (OK・NO_ORACLE 以外):"]
    lines += [f"- {p}: {c}" for p, c in fails] or ["- (なし)"]
    table = "\n".join(lines) + "\n"
    if args.table_out:
        Path(args.table_out).write_text(table)
    print(table)
    print(f"JSONL: {jsonl}\nCSV: {csv_path}")
    # exit: OBJ_MISMATCH/クラッシュ系があれば 1 (CI ゲートに使える)。
    hard = [c for p, c in fails]
    return 1 if hard else 0


def main() -> int:
    ap = argparse.ArgumentParser()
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
