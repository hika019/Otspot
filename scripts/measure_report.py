"""measure_report.py — issue 121 計測 MVP の JSONL レコーダ / スキーマ検証。

計測契約は issue 156 で v2 (schema_version=2): メモリ指標の分離
(cgroup charge peak / process maxrss / 適用済み limit read-back)、終了後
sleep を含まない WALL_MS 意味論、証拠階層による OOM 分類。v1 レコード
(schema_version 欠落) は従来キーのまま読み通る (check-schema は版を判別)。
過去 v1 JSONL の peak_rss_bytes は「cgroup peak か rusage のどちらか一方の
値」(PEAK_SOURCE 参照) だが列としては混合指標であり、新計測との直接比較は
README-measure-mvp.md の再解釈規約に従う。

Subcommands:
  plan        --suite-root DIR [--families lp,qp,milp]
              manifest.json から実行計画 (problem, rel_dir, file, family) を
              1 行 1 問題で stdout に出す (measure_baseline.sh が読む)。
  build       --suite-root DIR --run-root DIR --jsonl OUT [options]
              各問題の meta.json + run.env + solver stdout ログを突合し、
              1 問題 1 行の JSONL レコードを生成 (--table-out で md 表も)。
  check-schema JSONL [--require-all-ok]
              レコードの必須キー・型・null 規約 (未計測を 0 で埋めない) を
              検証。--require-all-ok では全問題が solver Optimal かつ
              known_objective と一致していることを CI ゲートとして要求する。

未計測項目の null 規約: 対応ゲートが無効 / ログに行が無い / 該当 path で
無い場合はフィールドを null にする (ゼロ埋めしない)。check-schema がこの
規約を機械検証するので、生成側は 0 を代入しないこと。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

# ============================================================================
# shared parsing helpers
# ============================================================================

KEYVAL_RE = re.compile(r"^([A-Za-z0-9_]+):\s+(.*)$")
PARSE_DONE_RE = re.compile(r"^PARSE_DONE: (\S+) \(([\d.]+)s\)")
SOLVE_DONE_RE = re.compile(r"^SOLVE_DONE: (\S+) (\w+) \(([\d.]+)s\)")
ALLOC_STATS_RE = re.compile(
    r"^ALLOC_STATS: \S+ alloc_bytes=(\d+) alloc_count=(\d+)"
    r" free_bytes=(\d+) free_count=(\d+)")
RESID_RE = re.compile(r"pf=([\d.eE+-]+) df=([\d.eE+-]+) gap=([\d.eE+-]+)")
OBJ_NOTE_RE = re.compile(r"obj=([\d.eE+-]+)")
SOLVER_LINE_RE = re.compile(r"^\s*=> solver=\S+ iters=(\d+)")
COUNTS_RE = re.compile(r"^\s*counts iter=(\d+) reg=(\d+) probe=(\d+) "
                       r"factor=(\d+) mat_o=(\d+) mat_p=(\d+) schur=(\d+) "
                       r"psd=(\d+) transpose=(\d+) pg=(\d+) lsq=(\d+) "
                       r"ir=(\d+) refit=(\d+) irls=(\d+)")
COUNTS_KEYS = ["ipm_iterations", "kkt_reg_retries", "kkt_health_probes",
               "kkt_factorize_attempts", "materialize_original_calls",
               "materialize_permuted_calls", "kkt_schur_builds", "psd_checks",
               "transpose_constructions", "postsolve_pg_iterations",
               "postsolve_lsq_iterations", "postsolve_ir_iterations",
               "postsolve_refit_iterations", "postsolve_irls_iterations"]

MILP_NON_COUNTER_KEYS = {
    "file", "status", "objective", "parse_ms", "wall_ms", "symmetry",
    "alloc_bytes", "alloc_count", "free_bytes", "free_count",
    "build_rows_calls", "build_rows_scanned_nnz", "per_node_us",
    "lp_solve_us_pct_wall", "node_propagation_us_pct_wall", "tree_cut_us_pct_wall",
    "rins_us_pct_wall", "rens_us_pct_wall", "local_branching_us_pct_wall",
    "branch_select_us_pct_wall", "conflict_us_pct_wall", "node_loop_other_us_pct_wall",
    "attribution_covered_pct_wall", "attribution_covered_pct_wall_root_inclusive",
    "error",
}


def parse_int(v: str) -> int | None:
    try:
        return int(v)
    except ValueError:
        return None


def parse_float(v: str) -> float | None:
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def read_run_env(path: Path) -> dict:
    """measure_solve.sh の KEY=VALUE sidecar。無ければ空 dict。"""
    out: dict = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k] = v
    return out


def parse_milp_log(text: str) -> dict:
    """milp_solve の key:value 全量をパース (残す — 5 キーに絞らない)。"""
    kv: dict[str, str] = {}
    for line in text.splitlines():
        m = KEYVAL_RE.match(line.strip())
        if m:
            kv[m.group(1)] = m.group(2).strip()
    return kv


def parse_qps_log(text: str) -> dict:
    rec: dict = {
        "parse_ms": None, "solve_ms": None, "solver_status": None,
        "bench_status": None, "objective": None, "iters": None,
        "residual": {"pfeas": None, "dfeas": None, "gap": None},
        "alloc": None, "qp_counts": None, "qp_attempts": 0,
    }
    for line in text.splitlines():
        m = PARSE_DONE_RE.match(line)
        if m:
            rec["parse_ms"] = float(m.group(2)) * 1000.0
            continue
        m = SOLVE_DONE_RE.match(line)
        if m:
            rec["solver_status"] = m.group(2)
            rec["solve_ms"] = float(m.group(3)) * 1000.0
            continue
        m = ALLOC_STATS_RE.match(line)
        if m:
            rec["alloc"] = [int(g) for g in m.groups()]
            continue
        m = SOLVER_LINE_RE.match(line)
        if m:
            rec["iters"] = int(m.group(1))
            r = RESID_RE.search(line)
            if r:
                rec["residual"] = {
                    "pfeas": parse_float(r.group(1)),
                    "dfeas": parse_float(r.group(2)),
                    "gap": parse_float(r.group(3)),
                }
            # full-precision objective (added for the measurement harness);
            # takes precedence over the %.2e obj= in the table-line note.
            r = re.search(r"obj=([\d.eE+-]+)\s*$", line)
            if r:
                rec["objective"] = parse_float(r.group(1))
            continue
        m = COUNTS_RE.match(line)
        if m:
            vals = [int(g) for g in m.groups()]
            if rec["qp_counts"] is None:
                rec["qp_counts"] = dict.fromkeys(COUNTS_KEYS, 0)
            rec["qp_attempts"] += 1
            for k, v in zip(COUNTS_KEYS, vals):
                rec["qp_counts"][k] += v
            continue
        # 結果テーブル行 (6 固定長 + note): PASS/TIMEOUT/... と obj/pf/df/gap。
        parts = line.split()
        if len(parts) >= 5 and parts[0] == "problem":
            rec["bench_status"] = parts[3]
            r = RESID_RE.search(line)
            if r and rec["residual"]["pfeas"] is None:
                rec["residual"] = {
                    "pfeas": parse_float(r.group(1)),
                    "dfeas": parse_float(r.group(2)),
                    "gap": parse_float(r.group(3)),
                }
            r = OBJ_NOTE_RE.search(line)
            if r and rec["objective"] is None:
                rec["objective"] = parse_float(r.group(1))
    return rec


# ============================================================================
# environment facts
# ============================================================================

def hardware_facts() -> dict:
    cores = None
    try:
        cores = os.cpu_count() or None
    except Exception:
        pass
    memtotal = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                memtotal = int(line.split()[1]) * 1024
                break
    except Exception:
        pass
    return {"cores": cores, "memtotal_bytes": memtotal}


def git_facts(repo: Path) -> dict:
    def run(*a: str) -> str | None:
        try:
            return subprocess.run(["git", "-C", str(repo), *a],
                                  capture_output=True, text=True,
                                  check=True).stdout.strip()
        except Exception:
            return None
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse",
                                                               "--abbrev-ref", "HEAD")}


# ============================================================================
# subcommands
# ============================================================================

def cmd_plan(args: argparse.Namespace) -> int:
    manifest = json.loads((Path(args.suite_root) / "manifest.json").read_text())
    fams = set(args.families.split(","))
    for p in manifest["problems"]:
        if p["family"] in fams:
            print(f"{p['problem']} {p['dir']} {p['file']} {p['family']}")
    return 0


def build_record(suite_root: Path, run_root: Path, p: dict, opts: dict,
                 repo: Path, obj_tol: float) -> dict:
    pdir = suite_root / p["dir"]
    meta = json.loads((pdir / "meta.json").read_text())
    # gen_ms は生成器の sidecar (meta.json は決定的に保たれる)。
    gen_ms = None
    gen_ms_path = pdir / "gen_ms.txt"
    if gen_ms_path.exists():
        try:
            gen_ms = float(gen_ms_path.read_text().strip())
        except ValueError:
            pass
    env = read_run_env(run_root / p["problem"] / "run.env")
    log_path = run_root / p["problem"] / "stdout.log"
    log = log_path.read_text() if log_path.exists() else ""

    # 計測契約 schema (measure_solve.py の RUN_ENV_SCHEMA)。v2 (issue 156) は
    # メモリ指標を分離 (cgroup charge peak / process maxrss / 適用済み limit)
    # し、v1 の混合 peak_rss_bytes は「max を取らない」互換フィールドへ。
    # schema_version をレコードに写すので、過去 JSONL との混在を機械判別できる。
    schema_version = parse_int(env.get("RUN_ENV_SCHEMA", "")) or 1

    def _bool(v: str | None) -> bool | None:
        if v in ("1", "0"):
            return v == "1"
        return None

    rec: dict = {
        "problem": p["problem"], "family": p["family"], "scale": p["scale"],
        "seed": p["seed"], "tier": meta.get("tier"),
        "schema_version": schema_version,
        **git_facts(repo), "hardware": hardware_facts(),
        "options": {"eps": opts["eps"], "timeout_s": opts["timeout"],
                    "threads": opts["threads"],
                    "ext_timeout_s": opts["ext_timeout"],
                    "mem_max": env.get("MEM_MAX"),
                    "solver": "qps_benchmark" if p["file"].endswith(".qps")
                              else "milp_solve"},
        "run_class": env.get("RUN_CLASS", "MISSING_RUN"),
        "exit_code": parse_int(env.get("EXIT", "")),
        "oom_kill": parse_int(env.get("OOM_KILL", "")),
        "mem_max_bytes": parse_int(env.get("MEM_MAX_BYTES", "")),
        "wall_ms": parse_int(env.get("WALL_MS", "")),
        "parse_ms": None, "solve_ms": None, "gen_ms": gen_ms,
        "peak_rss_bytes": parse_int(env.get("PEAK_BYTES", "")) or None,
        "alloc_bytes": None, "alloc_count": None,
        "free_bytes": None, "free_count": None,
        "status": None, "solver_status": None,
        "objective": None, "known_objective": p.get("known_objective"),
        "expected_status": p.get("expected_status"),
        "obj_rel_err": None, "obj_match": None,
        "residual": None, "counters": {},
        "certificate": {
            "known_obj_source": meta.get("known_obj_source"),
            "construction": meta.get("construction"),
        },
    }
    if schema_version >= 2:
        rec["options"]["kill_after_s"] = parse_float(env.get("KILL_AFTER", ""))
        rec["exit_signal"] = env.get("EXIT_SIGNAL") or None
        rec["scope_applied"] = _bool(env.get("SCOPE_APPLIED", ""))
        rec["configured_limit_bytes"] = parse_int(
            env.get("CONFIGURED_LIMIT_BYTES", ""))
        # effective は cgroup から read-back した実測 limit。未適用 / 観測不能
        # は null (設定値を「適用済み」として流用しない — v1 の誤りの源泉)。
        rec["effective_limit_bytes"] = parse_int(
            env.get("EFFECTIVE_LIMIT_BYTES", ""))
        rec["cgroup_memory_peak_bytes"] = parse_int(
            env.get("CGROUP_PEAK_BYTES", ""))
        rec["cgroup_peak_status"] = env.get("CGROUP_PEAK_STATUS") or None
        rec["cgroup_unreclaimable_sampled_bytes"] = parse_int(
            env.get("CGROUP_UNRECLAIMABLE_SAMPLED_BYTES", ""))
        rec["process_maxrss_bytes"] = parse_int(
            env.get("PROCESS_MAXRSS_BYTES", ""))
        # 互換 peak_rss_bytes は v2 では単一指標 (process maxrss) のコピー。
        # env 側の PEAK_BYTES も同値だが、分離フィールドから書くので契約が
        # 一意になる (異なる指標の max は二度と peak_rss と呼ばない)。
        rec["peak_rss_bytes"] = rec["process_maxrss_bytes"]
        rec["measurement_overhead_ms"] = parse_int(
            env.get("MEASUREMENT_OVERHEAD_MS", ""))
        rec["harness_total_ms"] = parse_int(env.get("HARNESS_TOTAL_MS", ""))
        rec["poll_interval_ms"] = parse_int(env.get("POLL_INTERVAL_MS", ""))
        rec["oom_kill_status"] = env.get("OOM_KILL_STATUS") or None
        rec["oom_evidence"] = env.get("OOM_EVIDENCE") or None
        # memory.events の張力カウンタ (oom = OOM 発火, max = hard limit 衝突
        # 回数)。oom_kill と同一読取なので観測状態は oom_kill_status に従う。
        rec["oom_attempts"] = parse_int(env.get("OOM_ATTEMPTS", ""))
        rec["limit_events"] = parse_int(env.get("LIMIT_EVENTS", ""))
    killed = rec["run_class"] not in ("OK",)
    if killed:
        # 外部 timeout / OOM / crash は solver 側の出力が途中で切れている。
        # 打ち切り分類だけを記録し、解・カウンタは null のまま残す (0 埋め禁止)。
        rec["status"] = rec["run_class"]
        return rec

    if rec["options"]["solver"] == "milp_solve":
        kv = parse_milp_log(log)
        rec["solver_status"] = kv.get("status")
        rec["status"] = kv.get("status")
        rec["objective"] = parse_float(kv.get("objective", ""))
        rec["parse_ms"] = parse_float(kv.get("parse_ms", ""))
        if rec["solve_ms"] is None and kv.get("wall_ms"):
            rec["solve_ms"] = parse_float(kv["wall_ms"])
        for key in ("alloc_bytes", "alloc_count", "free_bytes", "free_count"):
            if key in kv:
                rec[key] = parse_int(kv[key])
        counters = {k: parse_int(v) if parse_int(v) is not None else parse_float(v)
                    for k, v in kv.items() if k not in MILP_NON_COUNTER_KEYS}
        for k in ("build_rows_calls", "build_rows_scanned_nnz"):
            if k in kv:
                counters[k] = parse_int(kv[k])
        rec["counters"] = counters
    else:
        q = parse_qps_log(log)
        rec["parse_ms"] = q["parse_ms"]
        rec["solve_ms"] = q["solve_ms"]
        rec["solver_status"] = q["solver_status"]
        rec["status"] = q["bench_status"] or q["solver_status"]
        rec["objective"] = q["objective"]
        rec["residual"] = q["residual"]
        if q["alloc"]:
            (rec["alloc_bytes"], rec["alloc_count"],
             rec["free_bytes"], rec["free_count"]) = q["alloc"]
        counters = {}
        if q["qp_counts"] is not None:
            counters.update(q["qp_counts"])
            counters["qp_diag_attempts"] = q["qp_attempts"]
        if q["iters"] is not None:
            counters["iterations"] = q["iters"]
        rec["counters"] = counters

    if (rec["objective"] is not None and rec["known_objective"] is not None):
        denom = max(1.0, abs(rec["known_objective"]))
        rec["obj_rel_err"] = abs(rec["objective"] - rec["known_objective"]) / denom
        rec["obj_match"] = rec["obj_rel_err"] <= obj_tol
    return rec


def render_table(records: list[dict]) -> str:
    # proc_rss_MiB = process_maxrss_bytes (RSS 高水位。計測器 footprint を
    # 下駄として含む上界)、cg_peak_MiB = cgroup charge 高水位 (file cache 含む)。
    # 両者は別の物理量なので 1 列にマージしない (schema v1 レコードは n/a)。
    hdr = ("| family | scale | seed | status | obj_rel_err | wall_ms | parse_ms "
           "| solve_ms | gen_ms | proc_rss_MiB | cg_peak_MiB | alloc_MiB | alloc_count "
           "| nodes | build_rows_calls | build_rows_scanned_nnz | ipm_iter | schur |")
    sep = "|" + "---|" * 18
    lines = [hdr, sep]
    for r in records:
        c = r["counters"]

        def g(k: str, scale: float = 1.0, key: str | None = None) -> str:
            v = r.get(key or k)
            return "n/a" if v is None else f"{v / scale:.2f}" if scale != 1.0 else str(v)

        peak = r.get("process_maxrss_bytes")
        cg_peak = r.get("cgroup_memory_peak_bytes")
        alloc = r["alloc_bytes"]
        lines.append("|".join([
            "", r["family"], r["scale"], str(r["seed"]),
            str(r["status"]),
            "n/a" if r["obj_rel_err"] is None else f"{r['obj_rel_err']:.2e}",
            str(r["wall_ms"]),
            "n/a" if r["parse_ms"] is None else f"{r['parse_ms']:.1f}",
            "n/a" if r["solve_ms"] is None else f"{r['solve_ms']:.1f}",
            "n/a" if r["gen_ms"] is None else f"{r['gen_ms']:.1f}",
            "n/a" if peak is None else f"{peak / 2**20:.1f}",
            "n/a" if cg_peak is None else f"{cg_peak / 2**20:.1f}",
            "n/a" if alloc is None else f"{alloc / 2**20:.1f}",
            "n/a" if r["alloc_count"] is None else str(r["alloc_count"]),
            "n/a" if c.get("nodes") is None else str(c["nodes"]),
            "n/a" if c.get("build_rows_calls") is None else str(c["build_rows_calls"]),
            "n/a" if c.get("build_rows_scanned_nnz") is None else str(c["build_rows_scanned_nnz"]),
            "n/a" if c.get("ipm_iterations") is None else str(c["ipm_iterations"]),
            "n/a" if c.get("kkt_schur_builds") is None else str(c["kkt_schur_builds"]),
            "",
        ]))
    return "\n".join(lines)


def cmd_build(args: argparse.Namespace) -> int:
    suite_root = Path(args.suite_root)
    run_root = Path(args.run_root)
    manifest = json.loads((suite_root / "manifest.json").read_text())
    # --families で部分再計測 (QP 系統だけ再生成・再 solve して baseline の
    # 該当行のみ更新する運用) をサポート。plan と同じフィルタ意味論。
    fams = set(args.families.split(","))
    manifest["problems"] = [p for p in manifest["problems"]
                            if p["family"] in fams]
    repo = Path(__file__).resolve().parent.parent
    opts = {"eps": parse_float(args.eps), "timeout": parse_float(args.timeout),
            "threads": parse_int(args.threads),
            "ext_timeout": parse_float(args.ext_timeout)}
    records = []
    for p in manifest["problems"]:
        rec = build_record(suite_root, run_root, p, opts, repo, args.obj_tol)
        records.append(rec)
        rel = "n/a" if rec["obj_rel_err"] is None else f"{rec['obj_rel_err']:.2e}"
        print(f"[build] {rec['problem']}: run_class={rec['run_class']} "
              f"status={rec['status']} obj_rel_err={rel}",
              file=sys.stderr)
    jsonl = Path(args.jsonl)
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    with jsonl.open("w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"JSONL: {jsonl} ({len(records)} records)")
    table = render_table(records)
    if args.table_out:
        Path(args.table_out).write_text(table + "\n")
        print(f"table: {args.table_out}")
    print(table)
    return 0


# ============================================================================
# schema check
# ============================================================================

# v1・v2 共通の必須キー。peak_rss_bytes は互換フィールドとして両版に存在する
# (v1=混合 max、v2=process_maxrss_bytes のコピー。意味は schema_version で判別)。
REQUIRED_KEYS = [
    "problem", "family", "scale", "seed", "tier", "commit", "branch",
    "hardware", "options", "run_class", "exit_code", "oom_kill",
    "mem_max_bytes", "wall_ms", "parse_ms", "solve_ms", "gen_ms",
    "peak_rss_bytes", "alloc_bytes", "alloc_count", "free_bytes",
    "free_count", "status", "solver_status", "objective", "known_objective",
    "expected_status", "obj_rel_err", "obj_match", "residual", "counters",
    "certificate",
]
# schema v2 (issue 156) で追加された分離計測キー。v1 レコードには存在しない。
REQUIRED_KEYS_V2 = [
    "schema_version", "exit_signal", "scope_applied", "configured_limit_bytes",
    "effective_limit_bytes", "cgroup_memory_peak_bytes", "cgroup_peak_status",
    "cgroup_unreclaimable_sampled_bytes", "process_maxrss_bytes",
    "measurement_overhead_ms", "harness_total_ms", "poll_interval_ms",
    "oom_kill_status", "oom_evidence", "oom_attempts", "limit_events",
]
INT_OR_NONE = ["exit_code", "oom_kill", "mem_max_bytes", "wall_ms",
               "peak_rss_bytes", "alloc_bytes", "alloc_count", "free_bytes",
               "free_count"]
INT_OR_NONE_V2 = ["configured_limit_bytes", "effective_limit_bytes",
                  "cgroup_memory_peak_bytes",
                  "cgroup_unreclaimable_sampled_bytes", "process_maxrss_bytes",
                  "measurement_overhead_ms", "harness_total_ms",
                  "poll_interval_ms", "oom_attempts", "limit_events"]
FLOAT_OR_NONE = ["parse_ms", "solve_ms", "gen_ms", "objective",
                 "known_objective", "obj_rel_err"]
CGROUP_PEAK_STATUSES = ("final", "sampled", "unobserved")


def check_record(r: dict, idx: int) -> list[str]:
    errs = []
    for k in REQUIRED_KEYS:
        if k not in r:
            errs.append(f"[{idx}] key missing: {k}")
    for k in INT_OR_NONE:
        v = r.get(k)
        if v is not None and (not isinstance(v, int) or isinstance(v, bool)):
            errs.append(f"[{idx}] {k} must be int|null, got {type(v).__name__}")
    for k in FLOAT_OR_NONE:
        v = r.get(k)
        if v is not None and not isinstance(v, (int, float)):
            errs.append(f"[{idx}] {k} must be number|null, got {type(v).__name__}")
    if not isinstance(r.get("obj_match", None), (bool, type(None))):
        errs.append(f"[{idx}] obj_match must be bool|null")
    # 未計測の null 規約: ゲートless で 0 埋めされた alloc を弾く。
    if (r.get("alloc_bytes") is None) != (r.get("alloc_count") is None):
        errs.append(f"[{idx}] alloc_bytes/alloc_count must be both-null or both-set")
    if r.get("run_class") == "OK":
        # v2 は終了後 sleep を含まない生 wall なので、極短 run は 0ms になり
        # 得る (未計測との区別は null 側が担保)。v1 は 100ms 床で常に >0 だったが、
        # その床こそが v1 の計測誤差であり assert の根拠にしない。
        if r.get("wall_ms") is None or r["wall_ms"] < 0:
            errs.append(f"[{idx}] OK run must have wall_ms >= 0")
        if r.get("peak_rss_bytes") is not None and r["peak_rss_bytes"] <= 0:
            errs.append(f"[{idx}] peak_rss_bytes must be > 0 when measured")
    # build_record は OK 以外の全 run_class (KILLED_UNKNOWN / CRASH /
    # MISSING_RUN 含む) で solver ログ解釈を打ち切り objective/counters を
    # null にする。規律チェックは同じ集合に一致させよ (以前は
    # EXTERNAL_TIMEOUT/MEMCG_OOM のみで、CRASH 残骸レコードを素通しした)。
    if r.get("run_class") != "OK":
        if r.get("objective") is not None or r.get("counters"):
            errs.append(f"[{idx}] killed runs must keep objective/counters null")

    sv = r.get("schema_version", 1) or 1
    if sv < 2:
        return errs

    for k in REQUIRED_KEYS_V2:
        if k not in r:
            errs.append(f"[{idx}] key missing (v2): {k}")
    for k in INT_OR_NONE_V2:
        v = r.get(k)
        if v is not None and (not isinstance(v, int) or isinstance(v, bool)):
            errs.append(f"[{idx}] {k} must be int|null (v2), got {type(v).__name__}")
    rc = r.get("run_class")
    scope = r.get("scope_applied")
    # 互換フィールド契約: v2 の peak_rss_bytes は process_maxrss_bytes と同値
    # (異なる指標の max を peak_rss と呼ぶ契約は v2 では禁止)。
    if r.get("peak_rss_bytes") != r.get("process_maxrss_bytes"):
        errs.append(f"[{idx}] v2 peak_rss_bytes must equal process_maxrss_bytes "
                    f"(compat field is a copy, not a max)")
    # 適用されていない制限を「適用済み limit」として書かない。
    if r.get("effective_limit_bytes") is not None and not scope:
        errs.append(f"[{idx}] effective_limit_bytes set without scope_applied")
    st = r.get("cgroup_peak_status")
    if st is not None and st not in CGROUP_PEAK_STATUSES:
        errs.append(f"[{idx}] cgroup_peak_status invalid: {st}")
    if st == "unobserved" and r.get("cgroup_memory_peak_bytes") is not None:
        errs.append(f"[{idx}] unobserved cgroup peak must be null")
    if st in ("final", "sampled") and r.get("cgroup_memory_peak_bytes") is None:
        errs.append(f"[{idx}] observed cgroup peak must be non-null")
    # 証拠なし断定ゲート (measure_solve.classify_exit と同じ階層を JSONL 側で
    # 機械検証する — ランナー改版で分類契約がずれたらここで red になる)。
    ev = r.get("oom_evidence")
    memcg_touched = (r.get("oom_attempts") or 0) > 0 or (r.get("limit_events") or 0) > 0
    if rc == "MEMCG_OOM":
        if not r.get("oom_kill"):
            errs.append(f"[{idx}] MEMCG_OOM requires observed oom_kill >= 1")
    if rc == "MEMCG_OOM_SUSPECTED":
        # classify_exit の 2 経路 (memcg イベント / near-limit proximity) を
        # evidence 値で場合分けして各前提の欠落を弾く。
        if not scope:
            errs.append(f"[{idx}] MEMCG_OOM_SUSPECTED requires scope_applied")
        if ev == "memcg-events-without-kill-counter":
            if not memcg_touched:
                errs.append(f"[{idx}] SUSPECTED(events) requires oom/max counter >= 1")
        elif ev == "near-limit-without-counter":
            if r.get("effective_limit_bytes") is None:
                errs.append(f"[{idx}] SUSPECTED(near-limit) requires read-back limit")
            if r.get("cgroup_memory_peak_bytes") is None and \
                    r.get("cgroup_unreclaimable_sampled_bytes") is None:
                errs.append(f"[{idx}] SUSPECTED(near-limit) requires a "
                            "memory-evidence value")
        else:
            errs.append(f"[{idx}] MEMCG_OOM_SUSPECTED with unexpected "
                        f"evidence: {ev!r}")
    if rc == "OK" and r.get("oom_kill"):
        errs.append(f"[{idx}] OK with observed oom_kill>=1 must be MEMCG_OOM")
    if ev == "limit-pressure-recovered":
        # OK + limit 張力開証の組合せは classify_exit の該当分岐のみが生成する。
        if rc != "OK" or not scope or not memcg_touched:
            errs.append(f"[{idx}] limit-pressure-recovered requires OK + scope "
                        "+ oom/max counter")
    if ev == "final-events-no-kill" and rc not in ("EXTERNAL_TIMEOUT_KILL",
                                                   "KILLED_UNKNOWN"):
        errs.append(f"[{idx}] final-events-no-kill implies memcg kill ruled "
                    f"out, got run_class={rc}")
    if ev == "ambiguous-counter-missing" and rc != "KILLED_UNKNOWN":
        errs.append(f"[{idx}] ambiguous evidence must stay KILLED_UNKNOWN, "
                    f"got {rc}")
    if rc == "EXTERNAL_TIMEOUT" and r.get("exit_code") != 124:
        errs.append(f"[{idx}] EXTERNAL_TIMEOUT requires exit_code 124")
    return errs


def cmd_check_schema(args: argparse.Namespace) -> int:
    errs: list[str] = []
    n_ok = 0
    with open(args.jsonl) as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            errs.extend(check_record(r, idx))
            if args.require_all_ok:
                if r["run_class"] != "OK":
                    errs.append(f"[{idx}] {r['problem']}: run_class={r['run_class']}")
                elif not r.get("obj_match"):
                    errs.append(f"[{idx}] {r['problem']}: obj not verified "
                                f"(rel_err={r['obj_rel_err']})")
                else:
                    n_ok += 1
    if errs:
        print("SCHEMA CHECK FAILED:", file=sys.stderr)
        for e in errs:
            print("  " + e, file=sys.stderr)
        return 1
    print(f"schema OK ({sum(1 for _ in open(args.jsonl))} records"
          + (f", all {n_ok} verified-optimal" if args.require_all_ok else "") + ")")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("plan")
    p.add_argument("--suite-root", required=True)
    p.add_argument("--families", default="lp,qp,milp")
    p.set_defaults(fn=cmd_plan)

    b = sub.add_parser("build")
    b.add_argument("--suite-root", required=True)
    b.add_argument("--run-root", required=True)
    b.add_argument("--jsonl", required=True)
    b.add_argument("--table-out", default=None)
    b.add_argument("--families", default="lp,qp,milp")
    b.add_argument("--timeout", default="600")
    b.add_argument("--eps", default="1e-6")
    b.add_argument("--threads", default="1")
    b.add_argument("--ext-timeout", default="900")
    b.add_argument("--mem-max", default="12G")
    b.add_argument("--obj-tol", type=float, default=1e-5)
    b.set_defaults(fn=cmd_build)

    c = sub.add_parser("check-schema")
    c.add_argument("jsonl")
    c.add_argument("--require-all-ok", action="store_true")
    c.set_defaults(fn=cmd_check_schema)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
