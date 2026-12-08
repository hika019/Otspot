#!/usr/bin/env bash
# issue 156 同一バイナリ新旧ハーネス A/B (docs/investigations/issue156/report.md §3)。
# 旧ハーネス v1 を改修前 HEAD から復元し、同一の release バイナリに対して
# 旧 / 新 measure_solve.py を交互実行して WALL_MS とメモリ指標を比較する。
#
# 使い方 (main ビルド済みバイナリがある状態で):
#   git show 85dd0e06:scripts/measure_solve.py > /tmp/old_ms156.py
#   OUT_DIR=/tmp/ab156 bash docs/investigations/issue156/ab_harness.sh 5 2
# 第 1 引数 = 短時間問題の reps、第 2 引数 = lp_small_s1 の new 側 reps。
set -uo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
OLDH=${OLDH:-/tmp/old_ms156.py}
NEWH=$REPO/scripts/measure_solve.py
OUT=${OUT_DIR:-/tmp/ab156}
BINDIR=${BINDIR:-$(dirname "$(readlink -f "$REPO/target/release/qps_benchmark")")}
SUITE=$REPO/data/measure_mvp
TIMEOUT=600 EPS=1e-6 THREADS=1 MEMMAX=12G EXT_TIMEOUT=900
REPS=${1:-5}
LP_REPS=${2:-2}
export _BENCH_PARALLEL_CALLER=1
export OTSPOT_ALLOC_STATS=1
export OTSPOT_MIP_WORK_STATS=1

run_case() { # problem rel file harness tag reps [start]
  local problem="$1" rel="$2" file="$3" hrun="$4" tag="$5" reps="$6" start="${7:-1}"
  for r in $(seq "$start" "$((start + reps - 1))"); do
    local rdir="$OUT/$tag/$problem/$r"
    mkdir -p "$rdir"
    local unit="ab156-${tag}-${problem//[\/_]/-}-$r"
    if [[ $file == *.qps ]]; then
      mkdir -p "$rdir/stage"; cp "$SUITE/$rel/$file" "$rdir/stage/problem.qps"
      python3 "$hrun" --run-dir "$rdir" --unit-name "$unit" \
        --mem-max "$MEMMAX" --ext-timeout "$EXT_TIMEOUT" -- \
        "$BINDIR/qps_benchmark" "$rdir/stage" --eps "$EPS" --timeout "$TIMEOUT" \
        --threads "$THREADS" --solve-diagnostics >"$rdir/harness.log" 2>&1
    else
      python3 "$hrun" --run-dir "$rdir" --unit-name "$unit" \
        --mem-max "$MEMMAX" --ext-timeout "$EXT_TIMEOUT" -- \
        "$BINDIR/milp_solve" "$SUITE/$rel/$file" \
        --timeout "$TIMEOUT" --eps "$EPS" --threads "$THREADS" >"$rdir/harness.log" 2>&1
    fi
  done
  echo "[ab] $tag $problem x${reps} done"
}

for p in "qp_small_s1 qp/small_s1 problem.qps" \
         "qp_medium_s1 qp/medium_s1 problem.qps" \
         "qp_large_s1 qp/large_s1 problem.qps" \
         "milp_small_s1 milp/small_s1 problem.mps"; do
  run_case $p "$OLDH" old "$REPS"
  run_case $p "$NEWH" new "$REPS"
done
# lp_small_s1 は solver が重く ~230s/回。old 3 rep + new LP_REPS rep 目安。
# SKIP_LP=1 で該当ブロックを省略できる (スモーク用)。
if [[ ${SKIP_LP:-0} != 1 ]]; then
  run_case lp_small_s1 lp/small_s1 problem.mps "$OLDH" old 3
  run_case lp_small_s1 lp/small_s1 problem.mps "$NEWH" new "$LP_REPS"
fi

python3 - "$OUT" <<'PY'
import pathlib, statistics as st, sys
out = pathlib.Path(sys.argv[1])
def env(p):
    d = {}
    try:
        for line in (p / "run.env").read_text().splitlines():
            k, _, v = line.partition("=")
            d[k] = v
    except FileNotFoundError:
        pass
    return d
probs = ["qp_small_s1", "qp_medium_s1", "qp_large_s1", "milp_small_s1",
         "lp_small_s1"]
print("| problem | n | old wall min/med | new wall min/med | Δmed "
      "| old PEAK (MiB, src) | new proc_rss (MiB) | new cg_peak (MiB) |")
print("|---|---|---|---|---|---|---|---|")
for prob in probs:
    try:
        reps = sorted((out / "old" / prob).iterdir(), key=lambda x: int(x.name))
    except FileNotFoundError:
        continue
    ow, nw, op, nr, nc, src = [], [], [], [], [], set()
    for r in reps:
        o = env(r)
        n = env(out / "new" / prob / r.name)
        if o.get("WALL_MS"):
            ow.append(int(o["WALL_MS"]))
        if o.get("PEAK_BYTES"):
            op.append(int(o["PEAK_BYTES"]))
        if o.get("PEAK_SOURCE"):
            src.add(o["PEAK_SOURCE"])
        if n.get("WALL_MS"):
            nw.append(int(n["WALL_MS"]))
        if n.get("PROCESS_MAXRSS_BYTES"):
            nr.append(int(n["PROCESS_MAXRSS_BYTES"]))
        if n.get("CGROUP_PEAK_BYTES"):
            nc.append(int(n["CGROUP_PEAK_BYTES"]))
    f = lambda xs: f"{min(xs)}/{int(st.median(xs))}" if xs else "n/a"
    m = lambda xs: f"{min(xs)/2**20:.1f}" if xs else "n/a"
    d = (int(st.median(nw)) - int(st.median(ow))) if nw and ow else None
    print(f"| {prob} | {len(ow)} | {f(ow)} | {f(nw)} "
          f"| {d if d is not None else 'n/a'} | {m(op)} "
          f"({'|'.join(sorted(src)) or '-'}) | {m(nr)} | {m(nc)} |")
PY
