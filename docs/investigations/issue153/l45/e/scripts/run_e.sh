#!/usr/bin/env bash
# Phase E run harness (WP-E)。L5-D run_d.sh と同一の計測契約:
#   - 全 run: OTSPOT_Q153_PERF=1 (factorize 呼数/総時間/rung/nnzL を stderr 1 行)
#   - OTSPOT_Q153_DUMP=<dir>/dump.txt (solver が dump.txt.unscaled を併記)
#   - trace OFF (OTSPOT_Q153_TRACE 未設定 — D-2 タイミング行列と同条件)
#   - 条件 env は E00=無 / E01=Q153_BORDER=1 (F2)。他条件は引数で可。
#   - RSS/wall は a1 rssrun.py (getrusage(RUSAGE_CHILDREN).ru_maxrss;
#     cgroup peak ではない — 計測契約文言維持)。
#   - 外部 timeout (既定 600s、第 6 引数で上書き) → rc=124 を EXTERNAL_TIMEOUT 申告。
# usage: run_e.sh <runs_dir> <run_name> <cond E00|E01|...> <eps> <input.cbf> [timeout_s] [extra env...]
set -u
EV=/home/whisky/develop/evidence/issue153/l45/e
B=/home/whisky/develop/Otspot-wt/m153/target/release/examples/solve_cbf
RSS=/home/whisky/develop/evidence/issue153/l45/a1/rssrun.py
R=$1; name=$2; cond=$3; eps=$4; input=$5; tmo=${6:-600}; shift 6 || true
d="$R/$name"
if [[ -d $d ]]; then echo "skip $name (exists)"; exit 0; fi
mkdir -p "$d"
case $cond in
  E00) CONDENV=() ;;
  E01) CONDENV=(Q153_BORDER=1) ;;
  E10) CONDENV=(OTSPOT_Q153_F1=1) ;;
  E11) CONDENV=(OTSPOT_Q153_F1=1 Q153_BORDER=1) ;;
  *) echo "unknown cond $cond"; exit 2 ;;
esac
timeout --foreground "$tmo" env -u OTSPOT_Q153_F1 -u Q153_BORDER \
    -u Q153_ACCURATE_JDET -u OTSPOT_Q153_TRACE \
    OTSPOT_Q153_PERF=1 OTSPOT_Q153_DUMP="$d/dump.txt" \
    "$@" "${CONDENV[@]}" \
    /usr/bin/python3 "$RSS" "$B" --eps "$eps" "$input" \
  > "$d/stdout.csv" 2> "$d/stderr.log"
rc=$?
{
  echo "rc=$rc"
  grep -E "Maximum resident|Elapsed \(wall" "$d/stderr.log" | tr -s ' ' | tr -d '\t'
  grep -h "^\[q153" "$d/stderr.log" || true
} > "$d/meta.txt"
echo "done $name rc=$rc $(tail -1 "$d/stdout.csv")"
