# issue153 l45 a2b — 密 W²=P(w) の数学 + F1 (jdet/NT 安定化) 候補検証

> **訂正 (2026-12-07、ユーザ審査 §1 対応・独立再計算済み)**: 「jdet 符号反転は |ξ|≤1 帯のみ」は次元 d≥3 で**誤り** (反例: d=27・ξ=1.1612>1 で f64=+0.0/厳密 +5.6e-15 を構成)。production の逐次評価順序に対する正しい保証帯は |ξ| ≤ 1+(d−2)ρ (d=27 で ≈13.5、MC 15000 例で保証帯違反 0)。既知 checkpoint 3 件の ξ≤1 判定と結論は不変。xi_bound.md 参照。
> 全文の差替文と再計算コードは `docs/investigations/issue153/l45/_corrections/` を参照。


理論・設計班成果物 (Rust 実装対象の設計・数値根拠)。日付 2026-12-06。

## 内容
- `math_report.md` — 主成果物。Part A: W²=P(w) の固有系 (2×2 帰着)、SPD 条件、
  f64 摂動 bounds、jdet 符号反転の閾値法則 (ξ)、情報論的非回復、KKT 写像、
  負 Rayleigh 商の予測能限界の数理的位置づけ。Part B: F1 候補の比較表・推奨仕様。
  **実数 (math) と f64 (float) を節ごとに明示分離**。
- `scripts/`
  - `f1_lib.py` — 候補カーネル群 (naive/fma/neumaier/EFT+適応intフォールバック/
    double-double/factored/exact-int、oracle=Fraction)。IEEE f64 一致。
  - `sym_w2.py` — sympy 記号検証 (固有多項式、SPD、NT 恒等式、A²=P|_{jdet=1})。
  - `cone_classify.py` — 合成入力スイート (ξ グリッド×スカラー sweep×ランダム)
    での判定正誤・値精度・pre-rounding 情報損失実験。
  - `nt_propagation.py` — NT チェーン (s̄,γ,w̄,η,det_w,λ_min) の 60 桁参照伝播誤差、
    境界根 (q 公式 vs 現行)、README 機序再現。
  - `cancellation.py` — jdet 誤差境界の検証・反転確率 Monte Carlo・checkpoint 数値突合。
  - `kkt_amplify.py` — W² 摂動→KKT 条件数→方向誤差、平衡化/正則化の作用範囲。
  - `timing.py` — コスト比較。
- `results/*.json` — 全生結果。`small-checkpoints.json` は progress branch のコピー (参照用)。

## 再実行
- sympy 系: `/usr/bin/python3 scripts/sym_w2.py`
- fma 系: `/home/whisky/.hermes/installs/e7787ec6545e5a9a/environments/ae917e2eebec4146b63699c82eea364c/venv/bin/python3` (3.13, math.fma)
- 目安: cone_classify ~5s、kkt/timing ~15s、nt_propagation ~25min (mpmath 参照)。

## 主要結論 (詳細は math_report.md)
1. λ_min(W²) = η²(w̄₀−τ̄)² = 2η²·dist(w,∂Q)²、κ(W²)=(w̄₀+τ̄)⁴ (math、sympy 検証済)。
2. 格納 W² の負固有値は (d≥3) 格納 det_w ≤0 と同値 (V₂ 上の限制が det_w·I ちょうど)。
3. 符号反転は |ξ|:=|jdet|/(u(s₀²+‖t‖²)) ≤ 1 帯のみの事象; 反転確率 ≈ (1−|ξ|)/2。
4. 推奨 F1: **EFT(TwoProd+Neumaier)+後方誤差境界による適応 exact-int フォールバック**
   (ξ<1 帯誤判 0/1549、値相対誤差 ≤2e-15 全域、非有限 0、発火 1.28%) +
   境界根の q 公式+相対 eps。適用箇所 3: jdet(s,z)、det_w 再計算、max_step。
5. 絶対 eps=1e-14 は 2⁻³⁰ スケールで 96.7% 判定反転 (廃止対象)。
