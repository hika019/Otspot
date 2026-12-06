# 訂正断片 — 「検証 67/67」の内訳分離 (issue #153 §1-4)

対象主張 (原文、`d/README.md` L112-120):

> - Optimal 宣言 67 run / 全 114 run。
> - **eps-整合ゲート**は層別閾値 … **67/67 合格**。
>   (注・R3) verified_eps は非 Optimal run にも発動する参考値で、非 Optimal 47 run の
>   うち 45 run が通過する …。
> - strict 1e-8 系: 65/67。不合格 2 件は `d1_b100k_it21_E01/E11` のみ …

**種別: 不精确 (数値自体は正しいが「検証合格」の内訳が単一層に見える書き方)。
d 集の 67/67 は完全 KKT 検証で正しい。ただし portfolio (fam) の 20 run は
primal-only 検証であり、e 集計全体では「Optimal 144 件のうち 20 件は dual 側
検証不能」と内訳を明示する必要がある。**

## 全 Optimal run の分類集計 (再計算)

分類定義 (run 単位、`verify_breakdown.py`):
(i) 完全 KKT 検証 = primal 可行 + dual 可行 + 停止条件 + 相補性/残差 (ゲート全残差)
+ CVXPY/Clarabel オラクル obj 照合がすべて記録済みで閾値内。
(ii) primal-only = 残差のうち dual/stationarity が検証ダンプのレイアウト
欠落で検査不能 (残りは検査済)。
(iii) 目的値のみ / (iv) 検証不能。

| source | Optimal | (i) 完全 KKT | (ii) primal-only | (iii) | (iv) |
|---|---|---|---|---|---|
| d phase8 (regress_generic) | 67 | 67 | 0 | 0 | 0 |
| holdout_verify | 14 | 14 | 0 | 0 | 0 |
| fam_verify (portfolio) | 32 | 12 | **20** | 0 | 0 |
| perm_verify | 12 | 12 | 0 | 0 | 0 |
| e5_verify | 19 | 19 | 0 | 0 | 0 |
| **合計** | **144** | **124** | **20** | **0** | **0** |

- (ii) の 20 件 = `qcqp_portfolio_*` と `socp_portfolio_*` の全 Optimal run
  (dump-layout-gap: dual 残差フィールドが検証器レイアウトと不一致)。
  e/README は gap を申告済みだが 67/67 の見出しと並ぶと読み落とされる。
- (iii)(iv) は 0 — 「目的値だけしか見ていない」run は存在しない。
- family×条件×分類の全表: `scratch/m153fix/verify_breakdown_out.txt`
  (脚本 `scripts/verify_breakdown.py`、入力は phase8.jsonl + gate_mode 付き
  regress/holdout/fam/perm/e5 jsonl、origin/diag/qcqp-153-bench 側 docs)。
- d 集 67 件の詳細 (gate_mode 再計算):
  - 67/67 eps-整合ゲート合格 (原文どおり)。**うち 19 件は dual/stationarity
    残差が 1e-8 を超えつつ閾値 (2e-3/2e-5 級) 内**で通っている
    (list を out.txt に保存 — b100k@it17/19/21、s2b70000、s2b85000、
    x_ctl/x_orth 系)。
  - strict 1e-8 系 65/67、不合格 `d1_b100k_it21_E01/E11` (rd_inf 1.03/1.10e-5)。
    phase8 の `verified` フラグと完全一致 (verified=False の 2 件が厳密不合格)。
  - e 側の eps=1e-8 再実行で strict 不合格と出る 19 run のうち 17 run は
    d 集 verified=True — 閾値層 (1e-8 基準 vs 層別) の差であり矛盾ではないが、
    「strict 65/67」と「残差>1e-8 19 件」が同一 run 群に共存する説明がない。
    原文の「strict 1e-8 系 65/67」は**閾値 1e-5 級ゲートでの不合格**の意。

## README 訂正表現 (そのまま差替可)

> - Optimal 宣言 67 run / 全 114 run。d 集 67 run は**すべて完全 KKT 検証**
>   (primal/dual 可行・停止条件・相補性・CVXPY/Clarabel オラクル obj 照合) を
>   eps-整合ゲートで合格。うち 19 件は dual/stationarity 残差が 1e-8 超過
>   (層別閾値 2e-3/2e-5 級内)、strict ゲート不合格 2 件 (`d1_b100k_it21_E01/E11`)。
>   e 集計全体では Optimal 144 件のうち **20 件 (portfolio fam のみ) は dual 側
>   残差が検証器レイアウト欠落で検査不能 (primal-only 検証)**。残りは全項目検査済。
