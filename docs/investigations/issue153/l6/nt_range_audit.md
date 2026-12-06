# Issue #153 §4-4 — NT 演算全体の動的範囲監査 (overflow/underflow 経路列挙)

対象: `otspot-core/src/conic/cone.rs` の NT スケーリング連鎖
(`nt_scaling` → `Scaling::apply_w/apply_winv` → `w2_values_col_major`/
`border_values` → `jprod`/`jdiv`)。判定基準は「中間量が *真の出力* より先に
f64 範囲を外れるか」。外れる = 契約違反 (修正対象)、外れない = 正当な飽和
(inf/0) として契約に明文化。全修正は sentinel 付き (revert で fail 実測)。

## 経路一覧と処分

| # | 中間量 | 旧経路の破綻 | 処分 | sentinel |
|---|---|---|---|---|
| 1 | 直方体 `sqrt(s/z)` | `s=2^600, z=2^-600` → 比 `2^1200=inf` (真の w=2^600 は表現可能) | §4-2 済: `sqrt(s)/sqrt(z)` 分離 | `nt_scaling_extreme_scale_pairs_are_exact_range_safe` |
| 2 | SOC `jdet(s)`/`jdet(z)` | `s=2^600` スケールで `jdet=inf` (s̄ が 0 崩れ) | §4-2 済: `scale_to_unit` で単位帯評価、指数は eta に復元 | 同上 (case `600/0`, `0/-600`) |
| 3 | `eta=(ss/zz)^0.25` | 比 `2^1600=inf` (真の eta=2^400 は表現可能) | §4-2 済: 因子別 4 乗根 + `2^((se−ze)/2)` の整数/sqrt2 分解 | 同上 (case `401/0` で奇指数経路) |
| 4 | `gamma` の dot | 丸めた `sbar/zbar` から計算すると、丸め誤差 (~`2d·eps·|s̄|²`) が `dot≈1` を超え、内部点でも `dot=−1.93 → gamma=NaN` (実測ビット例 sentinel 参照)。**単なる補償和では救えない** (作用素の丸めが真) | §4-4: 正規化**前**の単位帯 `euclid_dot(sn,zn)/(ssr·zzr)` — 1 回の除算のみ丸め、内部入力で `dot ≥ 1−2^-51`、gamma は非有限化しない | `nt_scaling_near_boundary_dot_is_compensated` |
| 5 | `jdiv`: `rho=jdet(λ)` と分子 | `λ=2^400` 帯で `rho=inf`、`inf/finite→0` (真の u=2^−701 は表現可能)、`inf/inf→NaN` | §4-4: λ・v を単位帯化し `2^(ev−el)` を各成分に復元 (冪乗で rho は `2^2el`、分子は `2^(el+ev)` スケール — 厳密変形) | `jdiv_extreme_scale_blocks_are_scale_safe` |
| 6 | `border_values` の `eta·√2·wbar[k]` | 評価順 `(eta·√2)·wbar[k]`: `eta=2^1023.5` で中間 `inf`、`inf·0=NaN` (真の entry=0) | §4-4: `(eta·wbar[k])·√2` — 全中間量 ≤ 真の entry | `border_values_sqrt2_factor_applied_last` |
| 7 | `border_values` の `−eta²`, `eta·√2` | 真の KKT entry 自体が範囲外 | 正当な飽和。`inf` 行は既存の健常性 probe が拒否 → `NumericalError` (緩和・床で昇格しない) | (contract: `Scaling` doc) |
| 8 | `apply_soc` の括弧 (単位帯 `wbar`×未スケー `v`) | 単一 rhs が `~2^1000` 規模かつ `eta<1` のとき括弧が先回り overflow | 残存リスクとして契約明文化 (出力の縮約で救われるのは `eta < 2^-50` 相当の病的組合せのみ。KKT 側の rhs は単位帯近傍で生成される)。実測到達例が出ればスライススケーリングで拡張 | (contract: `Scaling` doc) |
| 9 | `jprod` の成分積 | 全中間 = 真の出力の因子 | 正当な飽和のみ。修正不要 | — |
| 10 | dense `W²` の `det_w = w0²−Σwk²` | 対角 entry `2w0²−eta²` の中間 `2w0²` は真の entry 以上を取りうる (entry 正則時に先回り inf) | 第 3 段階 (常時 border) で dense 材料化が消えるため修正ではなく削除側で解消。移行までの契約は「inf → probe 拒否」 | — |

## 到達可能性 (公開求解経路)

- QCQP→SOCP bridge は 1 二次形式あたり `d = n+2` の SOC 1 本。受け入れsuiteの
  `b50000` 以上では反復が近境界帯 (相対 `1e-16` 規模、診断 E で `c = −6.6e−7`
  実測) に入る — #4 の破綻帯は**公開経路で到達可能**。#1〜#3 の指数差 `2^400`
  級は公開 run では未観測だが、同じ `nt_scaling` 経路の契約違反であり、
  条件数 `1e10` 級で `s`/`z` の絶対スケール差は問題設計側で抑制されない
  (元 Mission §4-2 の数値例 `s=(2^400,0), z=(2^-400,0)`)。
- #5 の `jdiv` は corrector Newton rhs の共有経路。`lambda = w = eta·wbar` の
  規模が `2^400` 級になるのは #1〜#3 と同一条件。
- #6 は `eta ∈ (2^1023.5, MAX]` 必要 — 公開 run での観測はないが、
  #2/#3 と同じ「eta が表現可能なのに NaN を返す」契約違反の最後の経路。

## 独立オラクルの出し方

- #1〜#3: 軸点上の不変量 `W z = Winv s = (sqrt(a·c), 0)` (手計算 dyadic)。
- #4: 鏡像対 `z = (s0, −s1..)` では `dot = jdet(s)/jdet(s) = 1`、
  `gamma = 1`、`wbar = s/sqrt(jdet s)` が厳密 (代数恒等式)。破綻入力は
  f64 グリッドのランダム探索で発見したビット列を固定。
- #5: 閉形式 `u0=(l0v0−l1v1)/rho` を指数演算で明示評価 (2^800 を作らない)
  + 軸点で `u = v·2^-600` 一致。
- #6: `wbar[k]=0` の entry は真値 `0` 厳密。
