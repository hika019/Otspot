#!/usr/bin/env bash
# L4-A3: b50000 death-mechanism intervention matrix (issue #153).
# Each row = one experiment; results are reported as an intervention
# success/failure table (NO fix implied). Same measurement contract as
# run_a1.sh (rssrun wrapper, wall vs solver time separated).
set -u
A1DIR=$(cd "$(dirname "$0")" && pwd)
B=/home/whisky/develop/Otspot-wt/m153/target/release/examples/solve_cbf
I=/home/whisky/develop/evidence/issue153/l45/a1/inputs
R=${OUTROOT:-/home/whisky/.hermes/cache/scratch/l45a1}/a3

run() { # name prob eps [extra env...]
  local name=$1 prob=$2 eps=$3
  shift 3
  local d="$R/$name"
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
  echo "done $name $prob rc=$rc wall=$wall solver=$(tail -1 "$d/stdout.csv")"
}

S5=$R/../qcqp_ball_s2_b50000/stage
P=qcqp_ball_s2_b50000

# --- cold-start interventions (b50000) ---
run acc_$P $P 1e-6 Q153_ACCURATE_JDET=1
run wdet_$P $P 1e-6 Q153_WDET=compensated
run accwdet_$P $P 1e-6 Q153_ACCURATE_JDET=1 Q153_WDET=compensated
run w2reg1e-6_$P $P 1e-6 OTSPOT_Q153_W2REG=1e-6
run w2reg1e-8_$P $P 1e-6 OTSPOT_Q153_W2REG=1e-8
run theta0.5_$P $P 1e-6 OTSPOT_Q153_THETA=0.5
run f64only_$P $P 1e-6 OTSPOT_Q153_LADDER=f64only
run border_$P $P 1e-6 Q153_BORDER=1

# --- checkpoint-resumed interventions from the it=13 state (stall onset) ---
# fidelity control: plain resume must reproduce the cold trajectory.
run resume-base_$P $P 1e-6 Q153_RESUME_DIR=$S5 Q153_RESUME_IT=13
run resume-acc_$P $P 1e-6 Q153_RESUME_DIR=$S5 Q153_RESUME_IT=13 Q153_ACCURATE_JDET=1
run resume-w2reg_$P $P 1e-6 Q153_RESUME_DIR=$S5 Q153_RESUME_IT=13 OTSPOT_Q153_W2REG=1e-6
run resume-theta_$P $P 1e-6 Q153_RESUME_DIR=$S5 Q153_RESUME_IT=13 OTSPOT_Q153_THETA=0.5

# --- cross-problem controls ---
run acc_qcqp_ball_s2_b85000 qcqp_ball_s2_b85000 1e-6 Q153_ACCURATE_JDET=1
run w2reg_qcqp_ball_s2_b85000 qcqp_ball_s2_b85000 1e-6 OTSPOT_Q153_W2REG=1e-6
run acc_qcqp_ball_s2_b100000 qcqp_ball_s2_b100000 1e-6 Q153_ACCURATE_JDET=1
run acc_qcqp_ball_s2_b1000 qcqp_ball_s2_b1000 1e-10 Q153_ACCURATE_JDET=1
echo A3DONE
