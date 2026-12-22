#!/usr/bin/env python3
"""conic_harness.py — solve_cbf 実行 + 結果分類の共通部 (issue 132)。

run_conic_sweep.py / run_metamorphic.py の共有。1 solve は必ず
scripts/measure_solve.py 経由 (systemd-run --user --scope -p MemoryMax=…,
peak RSS 二重取得, EXTERNAL_TIMEOUT / MEMCG_OOM / CRASH 分離) で走らせ、
sidecar (run.env) と solve_cbf の CSV 行を突合してバグフロンティア 6 状態
律儀の分類を決める (skill .claude/skills/bug-frontier/SKILL.md)。

分類 (混同禁止 — 「解が出た」と「収束した」、「TIMEOUT」と「非収束」を潰さない):
  OK                  solve_cbf=Optimal かつ 予測目的値と許容差内
  CERTIFICATE_FAILED   --verify-certificate で Optimal の証明書を検証できない
  OBJ_MISMATCH        Optimal だが予測目的値と不一致 (④収束したが値が違う)
  NO_OPT_PROOF        SuboptimalSolution / LocallyOptimal 相当
                      (③実行可能解あり ≠ ④最適性証明なし)
  NON_CONVERGED       MaxIterations / Stalled (⑥軌跡 flat/振動側)
  SOLVER_TIMEOUT      solver 側 timeout status (⑤時間不足側の候補)
  SOLVER_INFEASIBLE   solver が Infeasible/Unbounded を返した (予測と矛盾)
  PARSE_ERROR         solve_cbf の ParseError 行
  UNSUPPORTED         solve_cbf の Unsupported 行 (形式未対応)
  EXTERNAL_TIMEOUT / MEMCG_OOM / CRASH / KILLED_UNKNOWN / MISSING_RUN
                      measure_solve.py の run_class を素通し (外部段の失敗)
  NO_ORACLE           solver は Optimal だが予測目的値が無く比較不能。
                      solver 失敗状態 (Infeasible/MaxIterations/Stalled/
                      Timeout…) はオラクル有無に非依存で上の分類を返す —
                      NO_ORACLE は失敗を隠すラベルではない (PR#151 P2-2)。
                      オラクル欠損自体はランナーの oracle_used フィールドで
                      開示する。
"""
from __future__ import annotations

import hashlib
import math
import tempfile
import subprocess
import sys
from pathlib import Path

# solver status 文字列 → 分類 (solve_cbf は SolveStatus を Display した文字列を
# CSV に出す。キーは otspot-core/src/problem/mod.rs の Display 実装と厳密一致
# させ、未知の文字列は SOLVER_UNKNOWN_* として素通しし OK に寄えない)。
# 旧キー "Numerical"/"TimeLimit" は Display に存在しない死キーで、実際の
# "NumericalError" が SOLVER_UNKNOWN_* に化けていた (PR#151 P2-2 の横展開)。
STATUS_CLASS = {
    "Optimal": None,  # None = 目的値比較に進む
    "SuboptimalSolution": "NO_OPT_PROOF",
    "LocallyOptimal": "NO_OPT_PROOF",
    "FeasiblePoint": "NO_OPT_PROOF",  # 実行可能点あり・最適性証明なし (③)
    "MaxIterations": "NON_CONVERGED",
    "Stalled": "NON_CONVERGED",
    "NumericalError": "NON_CONVERGED",  # 数値的非収束 (⑥)
    "ResourceExhausted": "NON_CONVERGED",  # solver 側リソース枯渇 (⑥側)
    "Timeout": "SOLVER_TIMEOUT",
    "Infeasible": "SOLVER_INFEASIBLE",
    "Unbounded": "SOLVER_INFEASIBLE",
}


def default_binary() -> Path:
    """計測バイナリの既定: リポジトリ ./target/release/examples/solve_cbf。

    bench_parallel.sh と同じ「リポジトリ相対 ./target/release/*」規約。
    worktree の target/ が空の場合は親リポジトリ (git common dir) にある
    本体の ./target/ へフォールバックする (Rust 変更ゼロの計測に再ビルド
    重複を要求しないため。来歴は provenance 側に実パスで記録される)。
    """
    repo = Path(__file__).resolve().parent.parent
    cand = repo / "target" / "release" / "examples" / "solve_cbf"
    if cand.exists():
        return cand
    try:
        # git >= 2.5 の --git-common-dir を使う。git 2.43 では未知の
        # --path-common-dir は「リビジョン名」として rc=0 で echo され、
        # check=True の例外経路を通らず無効なパスになる (worktree で実測)。
        common = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--git-common-dir"],
            capture_output=True, text=True, check=True).stdout.strip()
        alt = Path(common).parent / "target" / "release" / "examples" / "solve_cbf"
        if alt.exists():
            return alt
    except Exception:
        pass
    return cand


def binary_provenance(binary: Path, repo: Path) -> dict:
    """計測バイナリの識別 (issue 121 README 計測規約: sha256 を成果物に残す)。"""
    prov: dict = {"path": str(binary)}
    try:
        prov["sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
    except OSError:
        prov["sha256"] = None
    try:
        import os
        import datetime
        prov["mtime"] = datetime.datetime.fromtimestamp(
            os.path.getmtime(binary)).isoformat(timespec="seconds")
    except OSError:
        prov["mtime"] = None
    try:
        prov["repo_commit"] = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        prov["repo_commit"] = None
    return prov


def parse_runner_args(parser):
    """Share the opt-in flag and solve_cbf's open (0, 1) tolerance domain."""
    parser.add_argument("--verify-certificate", action="store_true",
                        help="solve_cbf --dump の元座標証明書を独立検証する")
    args = parser.parse_args()
    if args.verify_certificate:
        try:
            eps = float(args.eps)
        except ValueError:
            parser.error("--eps must be numeric")
        if not 0 < eps < 1:
            parser.error("--eps must be finite and in (0, 1)")
    return args


def solve_one(*, name: str, cbf: Path, binary: Path, measure_solve: Path,
              run_root: Path, unit_prefix: str, mem_max: str,
              ext_timeout: float, eps: float, verify_certificate: bool = False,
              original: Path | None = None, permutation_seed: int | None = None,
              reverse_blocks: bool = False,
              row_scale: float = 1., objective_scale: float = 1.) -> dict:
    """1 問題を measure_solve.py 経由で解いて記録 dict を返す。

    メモリ・終了関係のフィールドは計測契約 v2 (issue 156) で分離:
    cgroup_memory_peak_bytes (charge 高水位・cache 含む) と
    process_maxrss_bytes (ツリー RSS 高水位) は別の物理量。peak_rss_bytes
    は process_maxrss_bytes の互換コピーで、異なる指標の max ではない。
    """
    run_dir = run_root / name
    dump_args = []
    if verify_certificate:
        # Isolate both the certificate and the measurement sidecars per attempt.
        run_dir.mkdir(parents=True, exist_ok=True)
        run_dir = Path(tempfile.mkdtemp(dir=run_dir, prefix="verify-"))
        dump_root = run_dir / "dump"
        dump_args = ["--dump", str(dump_root)]
    cmd = [sys.executable, str(measure_solve), "--run-dir", str(run_dir),
           "--unit-name", f"{unit_prefix}-{name[:40]}",
           "--mem-max", mem_max, "--ext-timeout", str(ext_timeout),
           "--", str(binary), "--eps", str(eps), *dump_args, str(cbf)]
    subprocess.run(cmd, capture_output=True)
    env = _read_env(run_dir / "run.env")
    rec = {
        "run_class": env.get("RUN_CLASS", "MISSING_RUN"),
        "exit_code": _int(env.get("EXIT")),
        "wall_ms": _int(env.get("WALL_MS")),
        "measurement_overhead_ms": _int(env.get("MEASUREMENT_OVERHEAD_MS")),
        "cgroup_memory_peak_bytes": _int(env.get("CGROUP_PEAK_BYTES")),
        "cgroup_peak_status": env.get("CGROUP_PEAK_STATUS") or None,
        "process_maxrss_bytes": _int(env.get("PROCESS_MAXRSS_BYTES")),
        # 互換: v2 の peak_rss_bytes は process maxrss の同値コピー。
        "peak_rss_bytes": _int(env.get("PROCESS_MAXRSS_BYTES"))
                          or _int(env.get("PEAK_BYTES")),
        "scope_applied": {"1": True, "0": False}.get(env.get("SCOPE_APPLIED", "")),
        "effective_limit_bytes": _int(env.get("EFFECTIVE_LIMIT_BYTES")),
        "oom_kill": _int(env.get("OOM_KILL")),
        # memory.events 張力カウンタ (oom = OOM 発火, max = hard limit 衝突)。
        # 観測状態は oom_kill_status 共通。0 は「読めて発生なし」確認値。
        "oom_attempts": _int(env.get("OOM_ATTEMPTS")),
        "limit_events": _int(env.get("LIMIT_EVENTS")),
        "oom_kill_status": env.get("OOM_KILL_STATUS") or None,
        "oom_evidence": env.get("OOM_EVIDENCE") or None,
        "run_env_schema": _int(env.get("RUN_ENV_SCHEMA")),
        "solver_status": None, "objective": None,
        "solver_iters": None, "solver_time_s": None,
    }
    log = run_dir / "stdout.log"
    if log.exists():
        for line in log.read_text().splitlines():
            parts = line.split(",")
            if len(parts) == 5 and parts[0] == name:
                rec["solver_status"] = parts[1]
                rec["objective"] = _float(parts[2])
                rec["solver_iters"] = _int(parts[3])
                rec["solver_time_s"] = _float(parts[4])
    if verify_certificate:
        from conic_verify import verify_certificate as verify
        dump = dump_root / cbf.stem / "dump.txt.unscaled"
        rec["certificate_dump"] = str(dump)
        if rec["run_class"] == "OK":
            rec["certificate"] = verify(
                cbf, dump, status=rec["solver_status"] or "",
                objective=rec["objective"], eps=float(eps), original=original,
                permutation_seed=permutation_seed, reverse_blocks=reverse_blocks,
                row_scale=row_scale,
                objective_scale=objective_scale)
        else:
            rec["certificate"] = {
                "verified": False, "reason": rec["run_class"],
                "metrics": {}, "eps": float(eps)}
        # Non-finite CSV fields are evidence for the verifier, never JSON numbers.
        for key in ("objective", "solver_time_s"):
            if rec[key] is not None and not math.isfinite(rec[key]):
                rec[key] = None
    return rec


def classify(rec: dict, expected: float | None, tol_rel: float,
             tol_abs: float) -> tuple[str, float | None]:
    """記録 + 予測目的値 → (結果分類, obj_rel_err)。

    solver 側の確定分類 (NON_CONVERGED / SOLVER_TIMEOUT / SOLVER_INFEASIBLE /
    NO_OPT_PROOF) はオラクル有無に非依存で返す — 予測値欠損を理由に
    NO_ORACLE へ上書きしない (PR#151 P2-2: 上書きは sweep の exit から
    solver 失敗を消し、timeout/非収束の区別を失わせる)。NO_ORACLE は
    「Optimal だが比較不能」のみ。オラクルの欠損/使用はランナーが
    oracle_used フィールドで別に開示する。
    """
    if rec["run_class"] != "OK":
        return rec["run_class"], None
    st = rec["solver_status"]
    if st == "ParseError":
        return "PARSE_ERROR", None
    if st == "Unsupported":
        return "UNSUPPORTED", None
    cls = STATUS_CLASS.get(st)
    if cls is None and st != "Optimal":
        return f"SOLVER_UNKNOWN_{st}", None
    obj = rec["objective"]
    rel = None
    if expected is not None and obj is not None:
        rel = abs(obj - expected) / max(1.0, abs(expected))
        if "certificate" in rec and not math.isfinite(rel):
            rel = None
    if cls is not None:
        return cls, rel
    if "certificate" in rec and not rec["certificate"]["verified"]:
        return "CERTIFICATE_FAILED", rel
    if obj is None:
        return "SOLVER_UNKNOWN_no_objective", None
    if expected is None:
        return "NO_ORACLE", None
    ok = rel is not None and (rel <= tol_rel or abs(obj - expected) <= tol_abs)
    return ("OK" if ok else "OBJ_MISMATCH"), rel


def _read_env(path: Path) -> dict:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k] = v
    return out


def _int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _float(v):
    try:
        f = float(v)
        return f
    except (TypeError, ValueError):
        return None
