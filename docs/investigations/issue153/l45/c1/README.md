# issue #153 L5 / C-1+C-2+C-3 証跡ディレクトリ

自己点検: Hermes skill `investigation-review` references/mathematical-review.md
準拠 (独立再計算、既存コードを正当性の根拠にしない、成立条件の明示、
float 挙動と数学的命題の区別)。

## 結論 (3 行)

1. **同等性は数学的に厳密** (interior + clamping 非発動下): W²=η²(I+uuᵀ−vvᵀ)
   の符号付き rank-2 分解で、aux 消去の Schur complement が密系と恒等一致
   (mpmath 60桁 200サンプル worst rel **ちょうど 0**、inertia 一致、RHS 変換不要)。
   jdet→0 極限でも aux ブロック (対角 ±1 定数) は特異化しない。
2. **checkpoint 実測**: 同一状態 (b1000 dense 軌道 it20、δ=1e-10) で
   exact60 α=0.910449、境界付き f64 α=0.910354 (fwd err 1.2e-4)、
   密 f64 α=0.001302 (σ=0.949 に劣化、corrector fwd err 4.1)。
   全反復 sweep で分岐点は it19。round_exact=0.650 が示す通り死因の主体は
   jdet(w̄) f64 再評価の d² エントリ伝播。ただし it22 相当の状態では境界でも
   α=0.0025 (exact 0.391) — **F2 は状態汚染を防ぐのであって回復しない**。
3. **計算量**: 保存・構築 O(d²b)→O(db) (d=27,b=8: 3054→470 動的 nnz)、
   因子化は円錐 clique Θ(bd³)→Θ(bd)+x 側 rank-1 更新で、G/x 側飽和により
   全体は同比例で減らない。現行閾値 SOC_BORDER_MIN_DIM=256 は qcqp_ball
   (d=27) を本番で一度も境界に通さない — 閾値スイープが WP-D 最優先項目。

## 内容物

| ファイル | 中味 |
|---|---|
| reports/C1_equivalence_proof.md | 導出・条件付き証明・符号/正則化/RHS・方向復元・inertia・同等性破綻条件 |
| reports/C2_checkpoint_comparison.md | 修正ハーネス検証、精度収束 (60=80=120)、it0–21 sweep 表、it20/21/22×6表現×2NT段階 表 |
| reports/C3_complexity.md | 計算量表、飽和の論拠、閾値 256 再評価、WP-D 実測依頼 D1–D8 と予測値 |
| scripts/c1_schur_equivalence.py | sympy 恒等式 + Schur 同等性 + 境界スケーリング極限 (eps→1e-14) |
| scripts/c1_border_structural_check.py | 実 checkpoint NT 値での Schur/全系/縮約系突合 (4.4e-16) |
| scripts/c2_checkpoint_replay.py | 6 表現 f64 再現 + 60/80/120桁 exact 参照 + 指標一式 |
| scripts/c2b_trajectory_sweep.py | it0–21 全反復 dense/border vs exact sweep |
| scripts/c2x_pure_repr_error.py | 純表現別 forward/backward 分離テスト |
| out/c1_results.json | C-1 検証結果 (identity/Schur/inertia/boundary/randomized 全て合格) |
| out/c2_it20_fixed.json | it20/21/22 全再現生データ (dx/dz/ds 全成分含む) |
| out/c2b_sweep_fixed.log | sweep 全反復ログ |

## 既知の限界・未実施

- f64 ハーネスは emulated no-pivot LDLᵗ (faer 準拠クランプ 1e-13)。it0 で
  本番保存方向と 1e-15 で一致するが、クランプが発動する状態では faer と
  厳密一致しない (今回の対象反復では全ラダー nreg=0 なので影響なし)。
- 大規模 checkpoint (s2_b50000/100000) は保存に無いため未実施 → WP-D D2/D8。
- 60桁参照は「収束した数値参照」であり数学的厳密解の主張はしない。
- eigen_jordan 作用素は it22 で全ラダー失敗 (216,'growth') — 追加計測不要と
  判断 (近境界で λ⁻¹ 発散、構造上境界より不利)。
