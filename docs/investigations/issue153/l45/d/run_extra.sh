#!/usr/bin/env bash
# L5 追加課題 (ユーザ指示): (1) equilonly 破壊の機序分解 b85000,
# (2) H-B 判定 ORTHREG×W2REG 交差 b50000。run_d.sh 完走後に逐次実行。
set -u
EV=/home/whisky/develop/evidence/issue153/l45/d
B=/home/whisky/develop/Otspot-wt/m153/target/release/examples/solve_cbf
I=/home/whisky/develop/evidence/issue153/l45/a1/inputs
R=$EV/runs
RSS=/home/whisky/develop/evidence/issue153/l45/a1/rssrun.py

run() { # name input eps [env...]
  local name=$1 input=$2 eps=$3; shift 3
  local d="$R/$name"
  [[ -d $d ]] && { echo "skip $name"; return; }
  mkdir -p "$d"
  env OTSPOT_Q153_PERF=1 OTSPOT_Q153_TRACE=1 OTSPOT_Q153_DUMP="$d/dump.txt" "$@" \
    /usr/bin/python3 "$RSS" "$B" --eps "$eps" "$input" \
    > "$d/stdout.csv" 2> "$d/stderr.log"
  { grep -E "Maximum resident|Elapsed \(wall" "$d/stderr.log" | tr -s ' ' | tr -d '\t';
    grep -h "^\[q153" "$d/stderr.log"; } > "$d/meta.txt"
  echo "done $name $(tail -1 "$d/stdout.csv")"
}

# (1) equilonly 破壊の機序: b85000 を平衡化単一rungで (A1 は it14 NumericalError を報告)
run x_equilonly_s2b85000 $I/qcqp_ball_s2_b85000.cbf 1e-6 OTSPOT_Q153_LADDER=equilonly
# 対照: 同問題の無介入は d2_s2b85000_r1_E00 (D-2 側)。
# 機序分解用に b50000 側も同rung (破綻形が同型かの比較材料)。
run x_equilonly_s2b50000 $I/qcqp_ball_s2_b50000.cbf 1e-6 OTSPOT_Q153_LADDER=equilonly

# (2) H-B: orthant 床 vs SOC 床 vs 両方 (b50000、eps=1e-6、診断専用)
for f in 1e-8 1e-6; do
  run x_orth_${f}_s2b50000 $I/qcqp_ball_s2_b50000.cbf 1e-6 OTSPOT_Q153_ORTHREG=$f
  run x_w2_${f}_s2b50000 $I/qcqp_ball_s2_b50000.cbf 1e-6 OTSPOT_Q153_W2REG=$f
  run x_both_${f}_s2b50000 $I/qcqp_ball_s2_b50000.cbf 1e-6 OTSPOT_Q153_ORTHREG=$f OTSPOT_Q153_W2REG=$f
done
# 追加問い合: b85000 でも同交差 (成功問題への床の影響 — 破壊非破壊の確認材料)
run x_orth_1e-6_s2b85000 $I/qcqp_ball_s2_b85000.cbf 1e-6 OTSPOT_Q153_ORTHREG=1e-6
echo EXTRADONE
