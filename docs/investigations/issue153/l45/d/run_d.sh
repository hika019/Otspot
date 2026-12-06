#!/usr/bin/env bash
# L5-D: 2x2 factor experiment (F1 x F2) for issue #153.
# E00 = baseline; E10 = F1 (OTSPOT_Q153_F1=1); E01 = F2 border (Q153_BORDER=1);
# E11 = both. Measurement contract: OTSPOT_Q153_PERF=1 always; trace OFF for
# the D-2 timing matrix (trace-on recorded as its own condition in D-1/D-ctl).
set -u
EV=/home/whisky/develop/evidence/issue153/l45/d
B=/home/whisky/develop/Otspot-wt/m153/target/release/examples/solve_cbf
I=/home/whisky/develop/evidence/issue153/l45/a1/inputs
I7=$EV/inputs
R=$EV/runs
RSS=/home/whisky/develop/evidence/issue153/l45/a1/rssrun.py

envfor() { # E-cond -> env assignments
  case $1 in
    E00) ;;
    E10) export OTSPOT_Q153_F1=1 ;;
    E01) export Q153_BORDER=1 ;;
    E11) export OTSPOT_Q153_F1=1 Q153_BORDER=1 ;;
  esac
}

run() { # name eps input [extra env K=V ...]
  local name=$1 eps=$2 input=$3; shift 3
  local d="$R/$name"
  [[ -d $d ]] && { echo "skip $name (exists)"; return; }
  mkdir -p "$d"
  local st wall rc
  env -u OTSPOT_Q153_F1 -u Q153_BORDER -u Q153_ACCURATE_JDET \
      OTSPOT_Q153_PERF=1 OTSPOT_Q153_DUMP="$d/dump.txt" \
      Q153_INPUT="$input" EPS="$eps" "$@" \
      /usr/bin/python3 "$RSS" "$B" --eps "$eps" "$input" \
    > "$d/stdout.csv" 2> "$d/stderr.log"
  rc=$?
  {
    echo "rc=$rc"
    grep -E "Maximum resident|Elapsed \(wall" "$d/stderr.log" | tr -s ' ' | tr -d '\t'
    grep -h "^\[q153" "$d/stderr.log" || true
  } > "$d/meta.txt"
  echo "done $name rc=$rc $(tail -1 "$d/stdout.csv")"
}

# condition matrix per problem: env vars for E-cond set inline
cond_env() { # cond -> prints assignments
  case $1 in
    E00) echo ;;
    E10) echo OTSPOT_Q153_F1=1 ;;
    E01) echo Q153_BORDER=1 ;;
    E11) echo OTSPOT_Q153_F1=1 Q153_BORDER=1 ;;
  esac
}

run_c() { # name cond eps input
  local name=$1 cond=$2 eps=$3 input=$4
  # shellcheck disable=SC2046
  run "$name" "$eps" "$input" $(cond_env "$cond")
}

# ---------- Phase D-2: full solves, eps=1e-6, 2 repetitions ----------
for rep in r1 r2; do
  run_c d2_s2b50000_${rep}_E00 E00 1e-6 $I/qcqp_ball_s2_b50000.cbf
  run_c d2_s2b50000_${rep}_E10 E10 1e-6 $I/qcqp_ball_s2_b50000.cbf
  run_c d2_s2b50000_${rep}_E01 E01 1e-6 $I/qcqp_ball_s2_b50000.cbf
  run_c d2_s2b50000_${rep}_E11 E11 1e-6 $I/qcqp_ball_s2_b50000.cbf
  run_c d2_s2b100000_${rep}_E00 E00 1e-6 $I/qcqp_ball_s2_b100000.cbf
  run_c d2_s2b100000_${rep}_E10 E10 1e-6 $I/qcqp_ball_s2_b100000.cbf
  run_c d2_s2b100000_${rep}_E01 E01 1e-6 $I/qcqp_ball_s2_b100000.cbf
  run_c d2_s2b100000_${rep}_E11 E11 1e-6 $I/qcqp_ball_s2_b100000.cbf
  run_c d2_s3b100000_${rep}_E00 E00 1e-6 $I/qcqp_ball_s3_b100000.cbf
  run_c d2_s3b100000_${rep}_E10 E10 1e-6 $I/qcqp_ball_s3_b100000.cbf
  run_c d2_s3b100000_${rep}_E01 E01 1e-6 $I/qcqp_ball_s3_b100000.cbf
  run_c d2_s3b100000_${rep}_E11 E11 1e-6 $I/qcqp_ball_s3_b100000.cbf
  run_c d2_s2b85000_${rep}_E00 E00 1e-6 $I/qcqp_ball_s2_b85000.cbf
  run_c d2_s2b85000_${rep}_E10 E10 1e-6 $I/qcqp_ball_s2_b85000.cbf
  run_c d2_s2b85000_${rep}_E01 E01 1e-6 $I/qcqp_ball_s2_b85000.cbf
  run_c d2_s2b85000_${rep}_E11 E11 1e-6 $I/qcqp_ball_s2_b85000.cbf
  run_c d2_s2b70000_${rep}_E00 E00 1e-6 $I7/qcqp_ball_s2_b70000.cbf
  run_c d2_s2b70000_${rep}_E10 E10 1e-6 $I7/qcqp_ball_s2_b70000.cbf
  run_c d2_s2b70000_${rep}_E01 E01 1e-6 $I7/qcqp_ball_s2_b70000.cbf
  run_c d2_s2b70000_${rep}_E11 E11 1e-6 $I7/qcqp_ball_s2_b70000.cbf
done
# small strict-tolerance problem
for rep in r1 r2; do
  for c in E00 E10 E01 E11; do run_c d2_s2b1000_1em10_${rep}_$c $c 1e-10 $I/qcqp_ball_s2_b1000.cbf; done
done
# observer-effect control: trace ON vs OFF for E00 on the two stall problems
run d2_ctl_s2b100000_E00_traceON 1e-6 $I/qcqp_ball_s2_b100000.cbf OTSPOT_Q153_TRACE=1
run d2_ctl_s3b100000_E00_traceON 1e-6 $I/qcqp_ball_s3_b100000.cbf OTSPOT_Q153_TRACE=1

# ---------- Phase D-1a: stage capture (checkpoint recorder) ----------
# b1000/b50000 stages come from A1 (already under $R). New windows:
for p in s2b100000:qcqp_ball_s2_b100000 s3b100000:qcqp_ball_s3_b100000; do
  short=${p%%:*}; full=${p##*:}
  d="$R/d1_stage_$short"
  [[ -d $d/stage ]] || {
    mkdir -p "$d"
    env -u OTSPOT_Q153_F1 -u Q153_BORDER OTSPOT_Q153_PERF=1 Q153_STAGE_DIR="$d/stage" \
      /usr/bin/python3 "$RSS" "$B" --eps 1e-6 $I/$full.cbf \
      > "$d/stdout.csv" 2> "$d/stderr.log"
    grep -h "^\[q153" "$d/stderr.log" > "$d/q153.log" || true
    echo "stage $short done: $(tail -1 "$d/stdout.csv") iters=$(ls "$d/stage" | grep -c '^it[0-9]*_x$')"
  }
done

# ---------- Phase D-1b: resume matrix ----------
# windows: which problem, stage dir, iteration list
resume() { # short stagefrom cond it
  local short=$1 stage=$2 cond=$3 it=$4
  local eps=1e-6 inp=$I/qcqp_ball_s2_b50000.cbf
  case $short in
    b50k) inp=$I/qcqp_ball_s2_b50000.cbf ;;
    b100k) inp=$I/qcqp_ball_s2_b100000.cbf ;;
    s3_100k) inp=$I/qcqp_ball_s3_b100000.cbf ;;
    b1k) inp=$I/qcqp_ball_s2_b1000.cbf; eps=1e-10 ;;
  esac
  local name=d1_${short}_it${it}_${cond}
  local d="$R/$name"
  [[ -d $d ]] && { echo "skip $name"; return; }
  mkdir -p "$d"
  # shellcheck disable=SC2046
  env -u OTSPOT_Q153_ACCURATE_JDET OTSPOT_Q153_PERF=1 OTSPOT_Q153_TRACE=1 \
    OTSPOT_Q153_DUMP="$d/dump.txt" \
    Q153_RESUME_DIR="$stage" Q153_RESUME_IT="$it" $(cond_env "$cond") \
    /usr/bin/python3 "$RSS" "$B" --eps "$eps" "$inp" \
    > "$d/stdout.csv" 2> "$d/stderr.log"
  { grep -E "Maximum resident|Elapsed \(wall" "$d/stderr.log" | tr -s ' ' | tr -d '\t';
    grep -h "^\[q153" "$d/stderr.log"; } > "$d/meta.txt"
  echo "done $name $(tail -1 "$d/stdout.csv")"
}

S5=$R/qcqp_ball_s2_b50000/stage
S1=$R/qcqp_ball_s2_b1000/stage
for c in E00 E10 E01 E11; do
  for it in 8 11 13; do resume b50k "$S5" "$c" "$it"; done
  for it in 15 17 20 21; do resume b1k "$S1" "$c" "$it"; done
done
# big problems: windows depend on recorded stage coverage; resume where files exist
for it in 17 19 21; do
  if [[ -f $R/d1_stage_s2b100000/stage/it${it}_x ]]; then
    for c in E00 E10 E01 E11; do resume b100k "$R/d1_stage_s2b100000/stage" "$c" "$it"; done
  fi
done
for it in 15 16 17; do
  if [[ -f $R/d1_stage_s3b100000/stage/it${it}_x ]]; then
    for c in E00 E10 E01 E11; do resume s3_100k "$R/d1_stage_s3b100000/stage" "$c" "$it"; done
  fi
done
echo ALLDONE
