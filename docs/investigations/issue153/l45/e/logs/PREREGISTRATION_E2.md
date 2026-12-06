# E-2 holdout 事前登録 (宣言時刻: 2026-12-06T17:56:53+09:00)

## 入力 (生成後・求解前の SHA256)
e364cefbeace12ff42db93b849d16fc160235a5c4bafff6b37dfc6312f7c30fe  holdout_inputs/qcqp_ball_s3_b100000.cbf
9b4de474c320d6abb7fb5adb80c678654f2c3e920dfbe8990bde350ac37fdc35  holdout_inputs/qcqp_ball_s3_b50000.cbf
f9b33c43dda0ec6e67151eef14d35e73775de2ad3ddfae46f0da66160a8d1142  holdout_inputs/qcqp_ball_s5_b100000.cbf
5ecfc98b29939b900064f812eea4846e39d6eeabe0530cb9b8da2c6f2fceb64f  holdout_inputs/qcqp_ball_s5_b50000.cbf

## 既知重複の事前申告
qcqp_ball_s3_b100000.cbf (sha e364cefb…) は a1/q153 suite の既知失敗問と
ビット一致 (WP-D が F2 選択過程で使用済み)。厳密な holdout は
qcqp_ball_s3_b50000 / s5_b50000 / s5_b100000 の 3 問。
主指標は新生成 3 問の救援率とし、既知問は再現対照として併記する。

## 手順 (固定)
1. 入力 SHA 記録 (本ファイル)。
2. E00 (全 off) を全 4 問 × eps 1e-6 × 2 回 (r1,r2)、timeout 600s。
3. **E00 失敗集合を宣言** (logs/E00_FAILURE_SET.md、時刻付き)。
   宣言以降、集合の追加・削除を禁止。
4. E01 (Q153_BORDER=1=F2) を全 4 問 × 同条件 × 2 回。
5. 独立検証 (verify_generic.py、E-1 回帰合格版) を全 run に適用。

## 判定基準 (固定・事後緩和禁止)
- 救援: E00 失敗の各問で E01 が Optimal かつ独立検証 eps-整合ゲート合格。
  基準 = E00 失敗問題の E01 救援率 100%。
- 非破壊: E00 成功 (Optimal+検証合格) の各問で E01 も Optimal+検証合格、
  基準 100%。
- 再現性: 条件内 2 反復の (status, iters) 一致。
- 1 問でも基準外なら、救援率の実数・残差・死亡反復をそのまま報告する。
