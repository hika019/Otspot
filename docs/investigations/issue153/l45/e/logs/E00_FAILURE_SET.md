# E-2 E00 失敗集合宣言 (2026-12-06T18:19:13+09:00) — E01 求解前に固定

E00 (全 off, eps=1e-6, timeout 600s, 2 反復) 結果:

| 問題 | 生成 seed/budget | E00 r1 | E00 r2 | holdout 新問? |
|---|---|---|---|---|
| qcqp_ball_s3_b50000 | 3/50000 | Optimal 16it/1.53s | Optimal 16it/1.48s | 新 |
| qcqp_ball_s5_b50000 | 5/50000 | Optimal 14it/1.39s | Optimal 14it/1.39s | 新 |
| qcqp_ball_s5_b100000 | 5/100000 | Optimal 16it/5.93s | Optimal 16it/5.60s | 新 |
| qcqp_ball_s3_b100000 | 3/100000 | **NumericalError 19it/133s** | **NumericalError 19it/133s** | 既知重複 |

**宣言: E00 失敗集合 = {qcqp_ball_s3_b100000}** (宣言以降の追加・削除禁止)。

正直申告: 新生成 holdout 3 問では失敗が再現しなかった (E00 が成功)。
救援率の分母は既知問 1 件のみ — E-2 の「未知失敗の救援」主張は
サポート小であることを最終報告で明記する (基準自体は変更しない:
失敗集合の E01 救援 100% / E00 成功問題の E01 非破壊 100%)。
