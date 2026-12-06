# issue #153 L4/L5 A-2+B: 密 W²=P(w) の数学と jdet/NT スケーリング安定評価 F1 候補

作成: 理論・設計班 (A-2/B python prototype) 2026-12-06。
検証物: `scripts/{sym_w2,f1_lib,cone_classify,nt_propagation,cancellation,kkt_amplify,timing}.py`、
生結果: `results/*.json`。**実数上の成立 (math) と f64 挙動 (float) は節内で明示分離**する。
コード対応の一次ソース: `diag/qcqp-153-bench:otspot-core/src/conic/cone.rs`
(`jdet` L648, `nt_scaling` L611, `apply_soc` L597, `w2_values_col_major` L738,
`max_step`/`smallest_positive_root` L182–255)。

---

## Part A: 密 W² = P(w) = 2wwᵀ − jdet(w)J の数学

### A1 固有系 (2×2 帰着) — math

w = (w0, w1) ∈ R×R^{d−1}, τ=‖w1‖, J = diag(1,−I), jdet(w)=w0²−τ²,
P(w) = 2wwᵀ − jdet(w)J。R^d = V₁ ⊕ V₂ に分解する:

- V₁ = span{e₀, (0,ŵ₁)} (τ>0 で 2 次元、τ=0 で 1 次元)。V₁ は P(w)-不変で、
  正規直交基 (e₀, (0,ŵ₁)) での限制は
  **[[w0²+τ², 2w0τ], [2w0τ, w0²+τ²]]** (対称)。固有値 **(w0+τ)², (w0−τ)²**、
  固有ベクトル (e₀ ± (0,ŵ₁))/√2。
- V₂ = {x₀=0, x₁⊥w₁} (d−2 次元)。x∈V₂ に対し wwᵀx=0 かつ Jx=−x より
  **P(w)x = jdet(w)·x** — jdet(w) が d−2 重固有値。

固有多項式:
`χ(Λ) = ((Λ−(w0²+τ²))² − 4w0²τ²)(Λ−jdet(w))^{d−2} = (Λ−(w0+τ)²)(Λ−(w0−τ)²)(Λ−jdet)^{d−2}`。
積 = jdet(w)^d = det P(w) と整合。sympy 検証 (`results/sym_w2.json`:
`charpoly_d3_equals_predicted=true`、d=2/d=4 の固有値も一致)。

**λ_min と境界距離**: math 上で w ∈ int Q (w0>τ≥0) なら
λ_min(P(w)) = (w0−τ)²。実際 jdet=(w0−τ)(w0+τ) ≥ (w0−τ)² (w0+τ ≥ w0−τ>0) より
2×2 块の小さい方 (w0−τ)² が最小。SOC のユークリッド境界距離は
dist(w,∂Q) = (w0−τ)/√2 なので **λ_min = 2·dist(w,∂Q)²**。

**NT 正規化系 (コードの構成)**: w = η w̄、math 上で jdet(w̄)=1 (A5 の恒等式)。よって
(w̄0−τ̄) = 1/(w̄0+τ̄) であり
- λ_min(W²) = η²(w̄0−τ̄)² = η²/(w̄0+τ̄)²
- λ_max(W²) = η²(w̄0+τ̄)², λ_mid = η² (d−2 重)
- **κ₂(W²) = (w̄0+τ̄)⁴ = 1/(w̄0−τ̄)⁴** — コード `BlockStat.kappa` の注釈と一致。
- η² = √(jdet(s)/jdet(z)) より λ_min·λ_max = jdet(s)/jdet(z)。

**apply_soc 閉形式との関係 (math)**: A(w̄) := [w̄0, w̄1ᵀ; w̄1, I + w̄1w̄1ᵀ/(1+w̄0)] は
**A² = P(w̄) かつ JAJ = A⁻¹ を jdet(w̄)=1 の拘束下で満たす** (拘束多様体
(cosh a, sinh a·û) のパラメータ化で sympy 完全検証:
`A2_eq_Pw_hyperbolic_param=true`, `JAJ_is_Ainv_hyperbolic_param=true`)。
無制約の恒等式ではなく、残差は正確に
`A² − P(w) = (1−jdet(w))·[0, w1ᵀ; w1, 0]/(1+w0)`
(`A2_residual_free=true`)。即ち「W=ηA(w̄) が W²=P(w) であること」は
jdet(w̄)=1 を通じて成立し、**float で jdet(w̄) が壊れるとこの閉形式と P(w) が
乖離する** (両表現の等価性は NT 恒等式の健全性に依存)。

### A2 SPD 条件 — math

- P(w) の 2×2 块の固有値は (w0±τ)² ≥ 0 (常に非負、符号に依らない)。
  V₂ 上の固有値のみ符号を持つ。よって math 上
  **P(w) ⪰ 0 ⇔ jdet(w) ≥ 0; P(w) ≻ 0 ⇔ jdet(w) > 0 (d≥3)**。
  d=2 は固有値が平方のみなので jdet≠0 でも SPD (特異は jdet=0 のみ)。
- P(−w) = P(w) (偶性、sympy 検証) なので jdet>0 は int Q と int(−Q) の両方で成立。
  「W² SPD ⇔ w∈int Q」は **誤り (十分だが不要ではない)**。SPD 条件は正確には
  **jdet(w)>0**、つまり w ∈ int Q ∪ int(−Q)。
- 求解器の文脈: s,z ∈ int K なら NT 構成は math 上で常に jdet(w̄)=1, η>0 を与える
  (A5 恒等式) ので **実数上 W² は常に SPD**。SPD 破れは float 限定の事象。

### A2f (float) 格納行列の負の固有値 — det_w スカラーへの帰着

`w2_values_col_major` は格納成分を
`M̃_{rc} = fl(2·fl(w_r w_c)) − det_w·J_rc`, `det_w = fl(w0² − flΣfl(w_k²))`
(w = fl(η·w̄) の成分) として作る。**math Lemma**: d≥3 のとき V₂ 上の
M̃ の限制は正確に `det_w·I` (外積項は V₂ 上でゼロ、J は −I)。ゆえ
**格納 det_w < 0 ⟹ 格納 M̃ は固有値 det_w<0 をもつ (= 負 Rayleigh 商の存在)**。
d=2 も 2×2 块の det = det_w(2(w0²−τ²)−det_w) で同方向。2×2 块側の負化は
det_w > 2·jdet(w_f) を要し通常起きない。よって
**「格納 W² に負の Rayleigh 商がある」≈「スカラー det_w が ≤0」** —
判定が 400 ブロックの密行列チェックでなく det_w 1 スカラーに帰着する。
(kkt_amplify E5 で実測: margin=λ_min/‖E‖ は det_w の符号で ±に分かれる。)

### A3 f64 丸め摂動 bounds — float

(i) **仮定形 (task 指定の要素別相対)**: |δM̃_rc| ≤ u|M_rc| (u=2⁻⁵²) なら Weyl と
|δM| ≤ u|M| の作用ノルム評価から |δλ_min| ≤ u·c(d)·λ_max, c(d) ≤ √(d)
(実 arrow 構造では c≈2)。SPD 保持の十分条件:
**u·c(d)·κ(W²) < 1 ⟺ κ(W²) < ~2×10¹⁴ (d≤8)**。

(ii) **実際の δ は jdet 評価誤差に支配される**: 現行 `jdet` の誤差は
`|E| ≤ u·s0² + γ_{d−1}‖t‖² + u|A−B|, γ_k = ku/(1−ku)` (cancellation.py で 2×10⁴
ランダム検証、違反 0、worst ratio 0.46)。これを κ_cone(s):=(s0²+‖t‖²)/jdet(s) で書くと
rel.err(ss) ≤ u·κ_cone(s)。NT チェーンへ伝播:
s̄ = s/fl(√ss) ⇒ rel.err(s̄) ≈ u + ½u·κ_cone(s) (z 側も同様)、
γ,w̄,η を経由して **W² 成分の相対誤差 ≲ u·(κ_cone(s)+κ_cone(z))/2 + O(u)**、
λ_min の相対誤差は (w̄0−τ̄) の二乗性で増幅され
rel.err(λ_min(W²)) ≲ u·(κ_s+κ_z)·κ(W²)^{1/2}。
q153r の stall 点実測 (κ_cone(s)≈8×10¹⁰ → 相対 2×10⁻⁵) は (ii) の係数無しの
見積りと同オーダーで整合。
E1–E4 (kkt_amplify.json) は κ(W²)=1e3/1e5/1e7 の NT 一致状態での実測:
格納 W² の入力相対誤差 3.6e-15→2.9e-13、fwd err 4.1e-14→9.9e-11。

### A4 SPD 喪失条件 — float

- 十分: **λ_min(M̃) ≤ λ_min − ‖δM̃‖₂** なので λ_min ≤ ‖δM̃‖₂ で喪失し得る。
  丸めのみ (A3(i)) なら κ(W²) ≳ 1/(u·c(d)) ≈ 2×10¹⁴ が必要だが、
- **支配経路は det_w 再計算**: 格納 det_w の誤差 ≤ u(w0²+τ²) より
  負化事象 ⊇ {jdet(w_f) < ~u(w0²+τ²)}。w = ηw̄・jdet(w̄)=1 で書くと
  **P(w) の jdet が「格納 ulp」u·(w̄0²+τ̄²) 未満 ⇔ (w̄0+τ̄)² ≳ 1/u − (w̄0²+τ̄²)-補正
  ⇔ κ(W²) = (w̄0+τ̄)⁴ ≳ 1/u² の方ではなく、まず jdet(w_f) 自体が
  jdet 評価 cancellation で死む**: κ_cone(w) ≈ (w̄0²+τ̄²)/jdet(w_f) ≥ 1/u で
  符号が coin flip になる。stall 系では κ(W²) ≫ 10⁶ の時点でこの条件に入る。
- **NaN 経路 (README の非有限化 378 要素)**: ss=fjdet(s) ≤ 0 → sqrt 定義域
  (Rust `f64::sqrt` は NaN) → ssr=NaN → w̄,η,What,W² 全て非有限。これは
  A5 の閾値法則の ξ_s ≤ ~1 事象そのもの。KKT 側では SPD/負定定判定ではなく
  成分の非有限として現れる (factor/has-retry 全段が拒否)。

### A5 jdet cancellation: 符号反転の閾値法則と規模則 — float (境界は厳密)

ξ := jdet_true/(u·(s0²+‖t‖²)) とおく (dist 1 ulp 相当 ≈ ξ≈2)。
- **閾値法則 (math, 上界から自明)**: ξ > 1+O(γ_{d−1}) ⟹ 符号は f64 評価で不変
  (anti: jdet < −(u s0²+γT) ⟹ 負のまま)。反転が起こり得るのは **|ξ| ≤ 1** の帯のみ。
- **規模則 (反転確率)**: 丸め残差が一様性と仮定すると P(flip|ξ) ≈ (1−|ξ|)/2 (|ξ|≤1)。
  Monte Carlo (cancellation.json; 構成 ξ、d=3、4000 例/点):
  | ξ | −2 | −1.2 | −0.75 | −0.5 | −0.25 | 0 | 0.25 | 0.5 | 0.75 | 1.0 | 2.0 |
  | P_emp | 0 | 0.00025 | 0 | 0.2975 | 0.5685 | 0.572 | 0.55975 | 0.288 | 0 | 0 | 0 |
  | P_model=(1−|ξ|)/2 | 0 | 0 | 0.125 | 0.25 | 0.375 | 0.5 | 0.375 | 0.25 | 0.125 | 0 | 0 |
  単調な規模則 (|ξ|→0 で ~0.5、|ξ|≥1 で 0) は成立。点ごとの差は
  「構成 ξ ≠ stored ξ (s0 の丸めで ±1ulp シフト)」と有限サンプルによる
  (±1.2/1.1 での 1/4000 反転もこのシフト)。
- **checkpoint 数値との突合 (README 実測、cancellation.json `readme_crosscheck`)**:
  反転には |E| ≥ jdet_true が必要 = ξ ≤ 1。3 点すべて成立確認:
  s2_b100000#550 (naive 0, exact +1.4135e-15): implied ξ ≤ 1.0 (境界的)、
  s3_b100000#656 (naive −7.1054e-15, exact +1.0179e-15): ξ ≤ 0.125、
  s2_b1000#7 (naive −1.7764e-15, exact +6.4621e-17): ξ ≤ 0.035。
  いずれも「jdet_true が格納 ulp フロア u(s0²+T) の下」= 閾値帯。**数値は
  README 引用値からの逆算であり、元ビット列からの再現はビット保存を持つ実測班の仕事**。
- small-checkpoints (Optimal 終了点) z 側 min det = 1.3986e-24 は head~0.5–1 で
  **ξ ≈ 1e-8: naive 判定は硬币**。成功 run にも硬币裏の直前状態が普通にある
  (→A8 の予測能限界と直結)。

### A6 f64 に丸め済み入力からの情報論的非回復 — math+float

丸め像定理: fl: R^d → f64^d の逆像 ∏[v_i−½ulp, v_i+½ulp] が境界両側状态を含むとき、
格納ビットのみの任意アルゴリズムは**真状态の jdet 符号を決定できない**
(同じ入力が両符号の真状态を作るため)。境界両側を含み得る十分帯は
|jdet| ≤ ulp フロア = 閾値帯 |ξ|≤1 と一致。
実測 (pre_rounding_experiment, 2×10⁴ 例): exact-on-stored (最良の格納判定) 対
丸め前真符号の不一致率は ξ∈[0,1) 帯で **13.7%**、ξ≥1 全帯で **0%** —
保存による情報損失の所在が ξ≤1 帯に限られる (構成モデル上)。
帰結: **F1 系は「評価誤差」をゼロにできるが「保存誤差」は回復しない**。
保存誤差への forward error 下限: 真轨迹の距離 Ω(u·‖s‖²) は jdet で割って
相対 Ω(u·κ_cone)。方向誤差の床として残る (数値例は A7 の η_intrinsic)。
厳密判定可能な帯: |ξ|>1 では評価法の改良で保存 loss 帯との差が消える —
即ち**保存起因の誤判定は run 内では原理的に除去不能、評価起因は除去可能**。
この分離こそ F1 の数学的射程。

### A7 W² 摂動 → KKT 条件数 → 方向 forward error — float

K = [[δp I, 0, G₁ᵀ],[0, −δd I, G₂ᵀ],[G₁, G₂, −W²]] (kkt.rs と同じ符号構造)。
標準摂動: **‖δd‖/‖d‖ ≤ κ(K)·ε/(1−κ(K)ε)**, ε = ‖δK‖/‖K‖。
実測 (kkt_amplify.json, n=3,p=2,d=5, 60–80 桁比較; 各 case は NT 一致状態
s=W²z で格納 κ が 1e3/1e5/1e7 になるよう構成 — 目標 1e14 は f64 の格納上限
(A4 の det_w 機序) で到達不能、という事実自体が A4 の実証になっている):
| κ(W²_stored) | κ(K) | ε (jdet スケール相当) | 実測 fwd err | κ(K)ε |
|---|---|---|---|---|
| 1e3 | 8.2e2 | 1.0e-12 | 1.5e-12 | 8.4e-10 |
| 1e5 | 2.2e6 | 1.0e-10 | 4.7e-11 | 2.2e-4 |
| 1e7 | 2.2e7 | 1.0e-8 | 4.5e-8 | 0.22 |
κ(K)ε ≪1 では増幅は穏やか (1–4 桁程度; 上界は最悪ケースで実際の増幅は摂動の
固有方向依存)。**κ(K)ε ≳ 1 になった時点で方向は原理的に無意味** —
q153r の stall 点推定 (W² 相対 2e-5、κ(K) ≥ κ(W²) ≫ 1e10) は ε·κ ≫ 1 側にあり、
README の「同一初期状態から Newton dx 相対差 ~1.1」と整合。
- **平衡化 (rung 2, Jacobi DKD)**: 合同変形なので**解ベクトルは数学的に同一**
  (実測 recovery 差 1.1e-16)。入力の jdet 評価誤差を修復しない — 効くのは
  因子化過程の丸め/ピボットだけで、η_intrinsic と jdet 由来 ε はそのまま。
- **W² 正則化**: −W² にさらに −ρI (ρ = noise·max|W²|) を足すと数値的正則性は
  戻るが方向 bias = fwd err ρ 相当が必ず入る (実測 3.6e-6 ≫ 無摂動解差 9.9e-11)。
  kkt.rs が W² を正則化しない設計判断は「bias を正直に出す」側に正しい。
- **回復の境界**: rung1–4 (δ ladder→平衡化→DD-LDL→MINRES) はすべて
  K(格納成分) の再試行。**格納 det_w ≤0 のとき DD-LDL だけが「因子化誤差」を
  消すが「格納された det_w ≤0 自体」は入力なので消えない** — 入力が壊れている
  状態の共倒れは rung の増設では治らず、jdet 評価の置換 (F1) のみが
  K(δ) の成分を変える (README の「行列式評価だけ厳密に置換すると 378 要素が
  有限化」がまさにこの観測)。

### A8 負 Rayleigh 商の予測能限界 — b85000 事実の数理的位置づけ — float

A2f より「格納 W² に負 Rayleigh 商」は (ほぼ) det_w ≤0 というブロック単位
ベルヌーイ事象。b50000 (失敗) の 30/400 も b85000 (成功) も、この検定が
決定的になる帯 — margin := λ_min(M̃)/‖δM̃‖est ∈ [−1, +1] の灰帯 — にある。
灰帯では margin の符号は丸め残差の実現値が左右し、**run 成否 (方向が張るか) は
ブロックの負曲率の存在ではなく、Newton RHS (rc 経由の右辺) がその固有方向と
どれだけ角度を持つかで決まる**。E5 実測 (kkt_amplify.json): 同一 λ_min 規模・
同一 noise 規模の 8 ブロックで has_neg_RQ は全 true、harm 指標は RHS の
v_min への cos 角 0→1 で 6e-43→8e-12 (30 桁の応答)。
**位置づけ**: 「負 Rayleigh 商の存在」は失敗の必要ですらない事象の過大近似
(灰帯の定義により成功/失敗双方に生じる)。**予測指標候補**:
- (I1) per-block margin: λ_min / (u·max-row-norm 評価)。>1: SPD 保証、
  <−1: 負固有値確定、中間: 判定不能と明言 (灰帯の可視化)。
- (I2) harm H_blk = Σ_{λi<0} (vᵢᵀr̂)²/|λᵢ| ÷ (‖r‖²/λ_max): 角依存。
  H ≳ 1 のときのみ「方向が壊れる」と主張する。
- (I3) det_w の ulp 距離: A5 の ξ_w — 灰帯検出の最軽量版 (スカラー比較)。
F1 採用後は η が ε~2⁻⁵²κ·2⁻⁵² に落ち灰帯自体が希少化するため、これらの
指標は残すなら「診断」用途限定が正しい。

---

## Part B: F1 候補 — 実装比較 (float)

### B0 候補一覧 (f1_lib.py。Rust f64 と同一 IEEE 丸め、math.fma は正丸め)

(a) naive: 現行写像 (逐次加算)。 (b) fma: Kahan-FMA ドット+TwoProd 頭部。
(c) neumaier: naive 積+補償和。 (d) EFT: 全積 TwoProd(fma) + hi/lo Neumaier、
誤差境界 err を返す。**|j|≤err のとき int 厳密へフォールバックする適応版 (d′) を併用**。
(e) dd: fma 式 double-double (ffdd 型。精度 ~2⁻¹⁰⁵)。mpmath dps=60 を別経路の
参照に使用 (代用精度: dd≈2⁻¹⁰⁵、mpmath 参照は 2⁻²⁰⁰⁺)。
(f) factored: (|s0|−|t|)(|s0|+|t|)、|t| は Neumaier+正丸め sqrt、2^e プレスケイル。
(g) exact-int: 格納ビットの厳密整数判定 (決定論)。oracle は Fraction 同一。

### B1 円錐判定の真偽分離 (cone_classify.json, n=4212)

ground truth 系 **stored** (格納 f64 ビットの厳密 jdet — 評価誤差だけの分離)。
fp=真正→負化、fn=真負→正化、zeroed=真正→0。ξ 帯ミスクラス率:

| kernel | fp | fn | zeroed | ξ<1 帯誤判 | rel.err(正 det 値) max | 適応 fallback |
|---|---|---|---|---|---|---|
| a_naive | 17 | 212 | 178 | 23.3% | 1.2e2 | – |
| b_fma | 5 | 182 | 192 | 21.5% | 7.1e1 | – |
| c_neumaier | 43 | 86 | 34 | 7.6% | 5.7e1 | – |
| d_eft | 0 | 27 | 27 | 0.5% | **1.7e-15** | – |
| **d′_eft_adapt** | **0** | **0** | **0** | **0** | **1.7e-15** | **54 (1.28%)** |
| e_dd | 0 | 27 | 27 | 0.5% | 4.7e-15 | – |
| f_factored | 0 | 342 | 381 | 43.8% | 1.5e1 | – |
| g_exactint | 0 | 0 | 0 | 0 | (int) | – |

- **(2)(3) の要求**: 「正の微小 det を 0/負にしない」「真の負を正にしない」は
  d′ と g のみ全件達成。naive は ξ<1 帯の 23% を誤判、factored は 44% —
  **factored は符号判定に不適** (|t| の 1ulp が s0−|t| を跨ぐため。値精度も
  ξ<1 では O(1) 相対)。EFT/dd は符号は近完全 (27 件は subnormal 積の EFT 失効)、
  **値精度は ξ<1 を含み全域 ≤2e-15** — naive 120 倍誤差との対比が本表の主眼。
- **overflow/underflow/subnormal (要求 4)**: s² が 2^±1000 を超える/sq が subnormal の
  角ケースでは (a)(b)(c)(d)(e) は inf/nan/lo 失効を起こす (misclass 6–38 件、
  非有限 2 件)。**d′ は err=inf 検出で自動フォールバックし全件正確**
  (int 判定は exponent 範囲に無関係)。prescale なし EFT は overflow 域で
  inf>err が false になりフォールバック発火 = 設計として安全側に閉じる。
- **保存側下限**: pre-rounding 実験 — exact-on-stored でも丸め前真符号と
  ξ<1 帯で 13.7% 不一致 (ξ≥1 は 0%)。d′/g の「0 誤判」は stored 真に対する
  完全性であり、真状态に対しては §A6 の下限が移らない。

### B5 NT 中間演算への伝播 (nt_propagation.json; 60 桁参照)

状態 17 件: ξ_s ∈ {10⁻³…10²} と zdet~1e-16 級 (checkpoint 相当)。mp_chain
(mpmath dps=60、格納 f64 ビットに対する厳密パイプライン) に対する**最大**相対誤差:

| chain | ss | zz | γ | η | w̄₀ | w̄₁ | det_w | domain_fail |
|---|---|---|---|---|---|---|---|---|
| a_naive | 0.443 | 0.773 | 0.137 | 0.135 | 0.121 | 1.075 | 0.288 | 4/17 |
| b_fma | 0.279 | 0.773 | 0.137 | 0.135 | 0.121 | 0.934 | 0.288 | 4/17 |
| c_neumaier | 3.78 | 0.881 | 0.719 | 0.685 | 0.311 | 1.050 | 1.84 | 1/17 |
| d_eft | **1.6e-16** | **1.1e-16** | **4.2e-15** | **1.7e-16** | **4.2e-15** | **4.2e-15** | 6.4e-14* | 0/17 |
| e_dd | 0 | 1.2e-16 | 4.2e-15 | 1.7e-16 | 4.2e-15 | 4.2e-15 | 6.4e-14* | 0/17 |
| f_fact | 0.124 | 0.376 | 0.073 | 0.080 | 0.053 | 1.196 | 0.154 | 8/17 |
| d′(sqrtj=fact 混用) | 1.6e-16 | 1.1e-16 | 0.073 | 1.7e-16 | 0.053 | 1.196 | 6.4e-14* | 0/17 |

(*det_w はチェーン内で code と同じ naive 再計算のまま — F1 仕様ではここも
jdet_stable に置換する。以下は置換前の影響。)

教訓 (数値が示す):
1. **補償和 (b,c) では不足**: 積 t·t の丸めは補償できないため、ξ≈1 帯でも
   rel.err(ss) は u·κ_cone フロアに張り、neumaier は naive より悪い抽選結果を
   出す (3.78)。EFT (積そのものを二分) が必須。
2. d_eft/e_dd は ss,zz,γ,η,w̄ が ~1e-15 で 60 桁参照と一致 — κ_cone 増幅が
   実効消滅 (理論値 κ·2⁻¹⁰⁴; ξ≥1e-3 でも成立を実測)。
3. **λ_min(stored) の相対誤差は d_eft でも最大 139 倍**: w0−τ の二乗と det_w
   naive 再計算がチェーンの後段に残るため (A3-A4)。NT 因子を直しても
   `w2_values_col_major` の det_w 再計算と λ_min を直さない限り密 W² の
   固有系は壊れたまま — **F1 適用箇所は s,z の jdet + w の jdet(det_w) +
   境界根の 3 箇所**。
4. sqrt を fact 経路にすると (混用行) γ が 7% 壊れる — **sqrt は
   sqrt(jdet_stable) を使うこと** (打ち消しは j の計算に閉じ込め済みなので
   sqrt は素直でよい)。
5. f_fact は domain_fail 8/17 — 判定・スケーリング両用に不適 (B1 と一致)。

README メカニズム再現: 2 項 tail の random 探索 99 試行で 12 例が
「naive = 0.0 ちょうど (または負)、exact > 0 (1.9e-17〜3.0e-16), ξ ≤ 0.25」の
checkpoint 同型の署名を示した (readme_repro)。checkpoint 実ビットの再現では
なく機構の再現である (実ビットは実測班が保持)。

### B6 境界距離・fraction-to-boundary との整合 (nt_propagation.json `root`)

3000 例 (w は ξ∈[10⁻¹⁴,10²] で近境界、dw 外向き)。基準根は mp dps=60。
**現行 code 形** (逐次 aa/bb/cc + naive 判約公式 + 絶対 eps=1e-14) vs
**安定版** (aa/bb/cc はそのままでも可: q 公式 r=2c/(−b+sgn(b)√disc)、disc は dd、
絶対 eps を廃し係数スケーリング相対 eps):

| 統計 | 現行 code | 安定版 |
|---|---|---|
| 根の相対誤差 median | 2.1e-16 | 0 |
| 同 p99 | **5.2e17** | **2.1e-16** |
| 同 max | **6.4e19** | **3.0e-16** |
| 真根あり→None | 35/3000 | 0 |
| 真 None→数値化 | 0 | 0 |
| 2⁻³⁰ スケール変換で判定反転 | **2900/3000 (96.7%)** | (eps 相対化で不変) |

- 現行は cc の cancellation と (−b−√disc) 公式の cancellation で、真根が
  1〜2 桁の精度しか持たない事例が ~1% 以上に存在 (q153r の 8e-4 見積りは
  中央値近傍の話で、尾部は 17〜19 桁崩れる)。
- **scale_dep_hits=96.7% は絶対 eps=1e-14 の致命的スケール依存の直接証拠**
  (dw~0.1 の方向を 2⁻³⁰ で見ると aa≈8e-21 < 1e-14 → 二次項が「0」扱い →
  線形根に化ける。数学的に同一問題の等価スケーリングで判定が変わる =
  numerical-review の層 2/3 確定事象)。安定版の eps は係数ノルムの相対なので
  スケール不変 (設計上成立、直接の再測はしていない)。
- 安定版でも dd を使った disc と q 公式で全域 ≤3e-16 — 二次根側の F1 は
  **q 公式 + 相対 eps + (可能なら) dd disc** で確定。

### B7 時間コスト (timing.json; python 実測 ns/call — Rust では係数が見積り)

| kernel | d=3 | d=17 | naive 比 (d=3 / d=17) |
|---|---|---|---|
| a_naive | 244 | 584 | 1 / 1 |
| b_fma | 650 | 2983 | 2.7 / 5.1 |
| c_neumaier | 623 | 2172 | 2.6 / 3.7 |
| f_factored (no-prescale) | 485 | 1779 | 2.0 / 3.0 |
| f_factored | 1196 | 4151 | 4.9 / 7.1 |
| d_eft | 2374 | 8411 | 9.7 / 14.4 |
| e_dd | 2481 | 14120 | 10.2 / 24.2 |

python 固有の呼び出しオーバーヘッドを Rust では除外できる (TwoProd=mul+fma、
Neumaier=4 演算/term の線形ループ。Rust 見積は naive の 3–6 倍、fallback は
1.28% 発火×int 数 limb 演算)。KKT 因子化 (O(nnz)–O(nnz·√n)) と比べ jdet/NT は
iter あたり O(Σd_i) の成分でしかなく、この倍率は iter 時間に影響しない見込み
(実測班の Rust microbench で確認事項)。

## 推奨 F1 仕様 (複数可のうち第一候補) — 疑似コード

適用箇所は 3 所 (B5 教訓 3): `nt_scaling` の jdet(s),jdet(z)、
`w2_values_col_major` の det_w 再計算、`max_step` の二次根。

```text
jdet_stable(v):                       # (d′) EFT + 適応 int フォールバック
  (ph, pl) := TwoProd(v0, v0)         # fma による誤差-free 積
  (SH, C1) := NeumaierSum([ph] ++ [-hi(t, t) for t in tail])
  (SL, C2) := NeumaierSum([pl] ++ [-lo(t, t) for t in tail])
  (j, e)   := TwoSum 系列で j と後方誤差境界 err を合成
  if |j| > err: return (j, err)       # 典型路 (後方誤差 ~2^-104·scale)
  else:       return (exact_int_value(v), 0)     # 厳密路・決定的 (発火 1.28%*)
                #  inf/nan も自動でここに着地 (|inf| > inf == false)
sqrt_jdet(v):
  (j, err) := jdet_stable(v)
  if !(j > 0): return DOMAIN_FAIL     # 符号判定は厳密路込みで確定済み
  return sqrt(j)                      # 相対 ~u。fact 経路は使うな (B5 教訓 4)
dot_stable(a, b): TwoProd(fma) + Neumaier (境界付き; sbar.zbar と二次係数用)
max_step 二次根:
  aa,bb,cc := dot_stable 系で構成 (dw 側も EFT)
  disc := bb² − 4·aa·cc を dd/EFT で評価; disc < 0 (厳密境界判定) → None
  q := −(bb + copysign(√disc, bb))/2; 候補根 {q/aa, cc/q}; 最小正根
  絶対 eps=1e-14 は廃止し eps := 8u·(|aa|+|bb|+|cc|) の相対形へ
(* 発火頻度は合成スイート値。自然分布では ξ 密度に依存 — 実測班の trace で再測)
```

コスト見積り (B7): d′ のみ naive の 9.7–14 倍 (python 実測; Rust では TwoProd=
mul+fma・Neumaier=4 演算/term の線形ループなので 3–6 倍想定、fallback は
i128/リム整数で 35 リム以内)。iter 時間比への影響は無視可能の見込み
(Rust microbench は実測班確認事項)。
第二候補 (軽量版): cc/disc の dd と q 公式のみ (jdet は d′ を維持)。
非推奨: 補償和のみ (b,c) — ξ≈1 帯で naive と同じ抽選に戻る (B5 教訓 1)、
factored — 符号判定 44% 誤判・domain_fail 8/17 (B1, B5)。

禁止事項との整合: abs/clamp/固定 eps の追加なし。フォールバックは
「後方誤差境界が結果の絶対値を覆すときだけ、厳密判定に切り替える」適応精度で、
切替条件の数学的根拠は EFT 後方誤差境界 |j−j_true| ≤ err と
j ≠ 0 (格納) の整数性の間の決定的分離。

## 実数 vs 浮動小数の対応関係まとめ
- math (A1, A2, A6 前半): 固有系・SPD⇔jdet>0・NT 恒等式 jdet(w̄)=1・A²=P|_{jdet=1}・
  情報論的非回復 — **いずれも float の挙動に依存しない成立**。
- float (A2f, A3–A5, B 全部): 閾値法則 ξ≷1、反転確率規模則、det_w スカラー帰着、
  保存誤差/評価誤差の分離、候補間の誤差・コスト。
- 接続: 実数命題のうち「W² SPD」「jdet(w̄)=1」「A²=P(w)」「s̄ 定義」は float では
  すべて確率事象になる (A5)。F1 は「jdet 符号と値の厳密化」のみを恢复し、
  κ_cone の増幅は λ_min=Ω(u·κ) 帯 (灰帯) に残る。
