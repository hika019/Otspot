#!/usr/bin/env bash
# measure_baseline.sh — issue 121 計測 MVP 共通計測ハーネス (手動 baseline 手順)。
#
# gen_measure_mvp.py が生成した data/measure_mvp* スイートを、1 問題 = 1 外部
# scope (measure_solve.py) で解き、JSONL baseline artifact を生成する。
# bench_parallel.sh / solver_bench.sh は使わない・変更しない (既存 suite 挙動
# 不変の担保)。qps_benchmark は直接実行ガードがあるため、ハーネスが
# _BENCH_PARALLEL_CALLER=1 を代行設定する (単一問題専用ディレクトリで
# 1 プロセス 1 問題実行なので集計帰属は確定)。
#
# Usage:
#   bash scripts/measure_baseline.sh \
#       --suite-root data/measure_mvp [--run-root bench_results/measure_mvp_run] \
#       [--timeout 600] [--eps 1e-6] [--threads 1] [--jobs 1] \
#       [--mem-max 12G] [--ext-timeout 900] [--bin-dir target/release] \
#       [--families lp,qp,milp] [--jsonl bench_results/measure_mvp_baseline.jsonl] \
#       [--table-out bench_results/measure_mvp_baseline.md]
#
# 1 本のスモーク実行例 (CI と同じ手順、生成込み):
#   python3 scripts/gen_measure_mvp.py --tier ci --out-root data/measure_mvp_ci && \
#   bash scripts/measure_baseline.sh --suite-root data/measure_mvp_ci \
#       --run-root /tmp/mmvp_ci --timeout 60 --ext-timeout 120 --mem-max 6G \
#       --jsonl /tmp/mmvp_ci/baseline.jsonl && \
#   python3 scripts/measure_report.py check-schema /tmp/mmvp_ci/baseline.jsonl --require-all-ok
set -uo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SUITE="" RUNROOT="" TIMEOUT=600 EPS=1e-6 THREADS=1 JOBS=1 MEMMAX=12G
EXT_TIMEOUT=900 BINDIR="$REPO/target/release" JSONL="" TABLE=""
FAMILIES="lp,qp,milp"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --suite-root) SUITE="$2"; shift 2 ;;
    --run-root) RUNROOT="$2"; shift 2 ;;
    --timeout) TIMEOUT="$2"; shift 2 ;;
    --eps) EPS="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --mem-max) MEMMAX="$2"; shift 2 ;;
    --ext-timeout) EXT_TIMEOUT="$2"; shift 2 ;;
    --bin-dir) BINDIR="$2"; shift 2 ;;
    --jsonl) JSONL="$2"; shift 2 ;;
    --table-out) TABLE="$2"; shift 2 ;;
    --families) FAMILIES="$2"; shift 2 ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done
if [[ -z "$SUITE" || ! -f "$SUITE/manifest.json" ]]; then
  echo "usage: measure_baseline.sh --suite-root DIR (with manifest.json; see gen_measure_mvp.py)" >&2
  exit 2
fi
RUNROOT=${RUNROOT:-"$REPO/bench_results/measure_mvp_run"}
JSONL=${JSONL:-"$REPO/bench_results/measure_mvp_baseline.jsonl"}
mkdir -p "$RUNROOT" "$(dirname "$JSONL")"

# 計装ゲートはハーネス実行時のみ有効 (既定の bench 実行は影響を受けない)。
export _BENCH_PARALLEL_CALLER=1
export OTSPOT_ALLOC_STATS=1
export OTSPOT_MIP_WORK_STATS=1

FILTER_FAMS="$FAMILIES"
python3 "$REPO/scripts/measure_report.py" plan --suite-root "$SUITE" \
    --families "$FILTER_FAMS" > "$RUNROOT/plan.txt"

# family ごとに solver を出し分け: .qps → qps_benchmark (専用 stage dir)、
# .mps → milp_solve (LP/MILP 共通)。外部 timeout は solver 内部 timeout+300s。
run_one() {
  local problem="$1" rel_dir="$2" file="$3" family="$4"
  local rdir="$RUNROOT/$problem"
  mkdir -p "$rdir"
  local unit="mmvp-${problem//[\/_]/-}"
  if [[ "$file" == *.qps ]]; then
    mkdir -p "$rdir/stage"
    cp "$SUITE/$rel_dir/$file" "$rdir/stage/problem.qps"
    python3 "$REPO/scripts/measure_solve.py" --run-dir "$rdir" --unit-name "$unit" \
      --mem-max "$MEMMAX" --ext-timeout "$EXT_TIMEOUT" -- \
      "$BINDIR/qps_benchmark" "$rdir/stage" --eps "$EPS" --timeout "$TIMEOUT" \
      --threads "$THREADS" --solve-diagnostics
  else
    python3 "$REPO/scripts/measure_solve.py" --run-dir "$rdir" --unit-name "$unit" \
      --mem-max "$MEMMAX" --ext-timeout "$EXT_TIMEOUT" -- \
      "$BINDIR/milp_solve" "$SUITE/$rel_dir/$file" \
      --timeout "$TIMEOUT" --eps "$EPS" --threads "$THREADS"
  fi
  echo "[measure_baseline] $problem done (exit $?)"
}

if [[ "$JOBS" -le 1 ]]; then
  while read -r problem rel_dir file family; do
    run_one "$problem" "$rel_dir" "$file" "$family"
  done < "$RUNROOT/plan.txt"
else
  export REPO SUITE RUNROOT BINDIR TIMEOUT EPS THREADS MEMMAX EXT_TIMEOUT
  while read -r problem rel_dir file family; do
    ( run_one "$problem" "$rel_dir" "$file" "$family" ) &
    while (( $(jobs -r | wc -l) >= JOBS )); do wait -n; done
  done < "$RUNROOT/plan.txt"
  wait
fi

python3 "$REPO/scripts/measure_report.py" build \
  --suite-root "$SUITE" --run-root "$RUNROOT" --jsonl "$JSONL" \
  --families "$FAMILIES" \
  --timeout "$TIMEOUT" --eps "$EPS" --threads "$THREADS" \
  --ext-timeout "$EXT_TIMEOUT" --mem-max "$MEMMAX" \
  ${TABLE:+--table-out "$TABLE"}
