#!/usr/bin/env bash
# L4-A1/A3: instrumented runs (issue #153). Measurement contract (#156):
# solver-internal time = time_sec column of solve_cbf stdout; harness wall
# recorded separately here; RSS from /usr/bin/time -v (not a cgroup peak);
# OOM claims only from an actually observed kill.
set -u
A1DIR=$(cd "$(dirname "$0")" && pwd)
B=/home/whisky/develop/Otspot-wt/m153/target/release/examples/solve_cbf
I=/home/whisky/develop/evidence/issue153/l45/a1/inputs
R=${OUTROOT:-/home/whisky/.hermes/cache/scratch/l45a1}

run() { # prob eps rep [extra env assignments...]
  local prob=$1 eps=$2 rep=$3
  shift 3
  local d="$R/$prob/$rep"
  mkdir -p "$d"
  local st wall rc
  st=$(date +%s.%N)
  env "$@" OTSPOT_Q153_TRACE=1 OTSPOT_Q153_L4_DIR="$d" \
    OTSPOT_Q153_DUMP="$d/dump.txt" \
    /usr/bin/python3 "$A1DIR/rssrun.py" "$B" --eps "$eps" "$I/$prob.cbf" \
    > "$d/stdout.csv" 2> "$d/stderr_raw.log"
  rc=$?
  wall=$(python3 -c "import time,sys;print(f'{time.time()-float(sys.argv[1]):.2f}')" "$st")
  grep '^\[q153' "$d/stderr_raw.log" > "$d/trace.log" || true
  grep -v '^\[q153' "$d/stderr_raw.log" > "$d/timev.log" || true
  rm -f "$d/stderr_raw.log"
  {
    echo "rc=$rc"
    echo "wall_sec=$wall"
    echo "solver_csv=$(tr -d '\n' < "$d/stdout.csv")"
    grep -E "Maximum resident|Elapsed" "$d/timev.log" | tr -s ' ' || true
  } > "$d/meta.txt"
  echo "done $prob $rep rc=$rc wall=$wall solver=$(tail -1 "$d/stdout.csv")"
}

# A-1 population runs (each problem twice: same-condition noise check).
# r1 additionally dumps per-iterate checkpoints (Q153_STAGE_DIR) for the
# small repro and b50000, feeding A-3 checkpoint-resumed interventions.
run qcqp_ball_s2_b1000 1e-10 r1 Q153_STAGE_DIR=$R/qcqp_ball_s2_b1000/stage
run qcqp_ball_s2_b1000 1e-10 r2
run qcqp_ball_s2_b50000 1e-6 r1 Q153_STAGE_DIR=$R/qcqp_ball_s2_b50000/stage
run qcqp_ball_s2_b50000 1e-6 r2
run qcqp_ball_s2_b85000 1e-6 r1
run qcqp_ball_s2_b85000 1e-6 r2
run qcqp_ball_s2_b100000 1e-6 r1
run qcqp_ball_s2_b100000 1e-6 r2
run qcqp_ball_s3_b100000 1e-6 r1
run qcqp_ball_s3_b100000 1e-6 r2
echo A1DONE
