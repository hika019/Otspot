#!/usr/bin/env bash
# L5-D1 fix: stage dir must exist before the run (h4 writer does not mkdir).
set -u
EV=/home/whisky/develop/evidence/issue153/l45/d
B=/home/whisky/develop/Otspot-wt/m153/target/release/examples/solve_cbf
I=/home/whisky/develop/evidence/issue153/l45/a1/inputs
R=$EV/runs
RSS=/home/whisky/develop/evidence/issue153/l45/a1/rssrun.py

for p in s2b100000:qcqp_ball_s2_b100000 s3b100000:qcqp_ball_s3_b100000; do
  short=${p%%:*}; full=${p##*:}
  d="$R/d1_stage_$short"
  rm -rf "$d"
  mkdir -p "$d/stage"
  env -u OTSPOT_Q153_F1 -u Q153_BORDER OTSPOT_Q153_PERF=1 Q153_STAGE_DIR="$d/stage" \
    /usr/bin/python3 "$RSS" "$B" --eps 1e-6 $I/$full.cbf \
    > "$d/stdout.csv" 2> "$d/stderr.log"
  grep -h "^\[q153" "$d/stderr.log" > "$d/q153.log" || true
  echo "stage $short: $(tail -1 "$d/stdout.csv") recorded_iters=$(ls "$d/stage" | grep -c '^it[0-9]*_x$')"
done
echo STAGESDONE
