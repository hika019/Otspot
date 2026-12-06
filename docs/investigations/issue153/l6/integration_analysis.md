# Issue #153 本番修正統合 — §3 統合分析 (R2 vs F1/F2 5 観点差分と採用判定)

本分析の時点の本番基準: `origin/main` = `f52a1964`。作業 branch:
`feat/conic-border-production-153` (この doc を含む)。

## 0. 対象と系譜 (一次ソース)

| 系統 | 所在 | 内容 |
|---|---|---|
| **main** | `f52a1964` | 現行本番。dense/border 併存 (`SOC_BORDER_MIN_DIM=256` 閾値)、`amd_pinned_aux`、naive 演算 |
| **R2** | `53506d98` (branch `origin/diag/q153-oldprobe` = ローカル `fix/conic-soc-border-153-r2`) | 「fix(conic): SOC 近境界で NumericalError になる問題修正 (#153)」。full border 統一 + 補償 Dot2 + 安定根 + lockstep ordering 選択。差分 2844 挿入 / 395 削除 |
| **R1** | `bf54d2b2` (branch `fix/conic-soc-border-153`) | R2 の前試作。R2 が main から直接作られ (merge-base = `f52a1964`)、R1 の祖先は R2 に含まれない。本分析の対象は R2 (タスク指定) |
| **F1** | `c65637cf` (branch `origin/diag/qcqp-153-bench`) | `OTSPOT_Q153_F1=1` ゲート。`stable.rs` 695 行新規: EFT+Neumaier+lo 再投入 jdet、後方誤差境界発火時の dyadic exact-int フォールバック、EFT dot、dd 判別式の `q` 公式 (相対閾値 `8u(|aa|+|bb|+|cc|)`) |
| **F2** | `origin/diag/qcqp-153-bench` の `Q153_BORDER` env | border 経路強制。**実装は main の既存 border そのもの** (`Blocks::new` に `border || d >= SOC_BORDER_MIN_DIM` の分岐を足すだけ。`cone.rs`/`kkt.rs` の border 数式・ordering は main と無変更 — diff で確認) |

系譜の訂正: タスクは「過去 PR #148 の系譜」と指示したが、PR #148 は simplex mint reverify 修正
(`issue/diag-bounded-routing-139-140`、2026-12-04 マージ) で conic とは無関係
(`gh pr view 148 --json title,headRefName` で確認。レビュー履歴は Codex クリーンレポートのみ)。
`53506d98` に対応する PR は未作成 (`gh pr list --state all --head diag/q153-oldprobe` は空)。
R2 のレビュー履歴は実質 commit message とコードのみが一次ソース。

診断 branch の実験数値 (D/E 班) の引用箇所には `D:` `E:` を付け、**本番コミットでの
再検証は第 4 段階で別途行う** (診断 branch 結果の本番検証への流用禁止)。

## 1. 5 観点差分表

数式レベル (N = SOC 次元 d、u = √2·w̄、v = √2·e₀、γ_n = n·eps/(1−n·eps)) と
コードレベル (main 行番号は f52a1964 の `otspot-core/src/conic/`)。

### 観点 1 — 演算方式 (jdet / Lorentz 内積 / Jordan 積)

| | 数式 | コード |
|---|---|---|
| main | `jdet v = v0² − Σ vk²` を naive 加算。絶対誤差 ≲ `eps·d·(v0²+Σvk²)` — 近境界 (真値が ulp 帯) で符号反転しうる | `cone.rs:368 jdet`、`cone.rs:128 jprod`、`cone.rs:151 jdiv`、`w2_values_col_major:458` の `det_w` 再計算、いずれも未補償 |
| R2 | `lorentz_dot(x,y)`: TwoProd(FMA)+TwoSum の Ogita–Rump–Oishi `Dot2`。挙動は倍精度 1 丸め近似、誤差 ≲ `eps·|x'y| + γ_n²|x|'|y|` — 相殺比 `< 1/(n²eps)` まで**値相対**の誤差。`jdet = lorentz_dot(v,v)`、`jdiv` の rho/Lorentz 内積、`max_step` の aa/bb/cc に適用。`jprod`・`apply_soc` の dot は**未補償のまま** | `cone.rs` の `lorentz_dot/two_prod/two_sum` (R2 hunk)、`jdiv`・`max_step` 呼び出し変更 |
| F1 | `jdet_eft`: TwoProd + Neumaier 後方補償 + lo 項再投入。後方誤差境界 `err > |j|` 発火時のみ dyadic exact-int (f64 bit の厳密二乗和、u64 リム + ldexp 復元) フォールバック。`dot_signed_eft/dot_eft`。abs/clamp/固定 eps なし | `stable.rs` (jdet_stable/jdet_exact/Limbs/dd)、適用点は nt_scaling の jdet(s)/jdet(z)、`w2_values` の det_w、max_step 根の 3 箇所。**全て `OTSPOT_Q153_F1` ゲート**、off では既存経路ビット一致 |
| F2 | main と同一 (表現のみ切替、演算方式無変更) | — |

### 観点 2 — KKT 表現 (W² ブロック)

| | 数式 | コード |
|---|---|---|
| main | `d < 256`: dense 上三角 `W² = 2ww^T − jdet(w)J` (Θ(d²) エントリ)。`d ≥ 256`: rank-1 border `−W² = −eta²I − eta²uu^T + eta²vv^T` を aux 変数で表現 (d diag + d couplingU + 1 couplingV + aux 2 列/錐)。両表現は厳密算術で同一 | `cone.rs:16 SOC_BORDER_MIN_DIM`、`visit_w2_pattern:383`、`visit_border_pattern:428`、`kkt.rs:279 build_skeleton` |
| R2 | **全 SOC で border 固定、dense を本番から除去**。根拠は性能でなく健全性: 近境界 (w̄₀≫1) では `W²` の最小固有値 `~eta²/(4w̄₀²)` が dense エントリの丸め誤差 `eps·2w̄₀²eta²` を下回り、材料化 dense 行列は固有値符号を失う (不定として因数分解される)。border エントリは「当該錐の dz 行より後ろで aux を消去する」条件下で `O(eps·√κ)` 誤差 (R2 doc 主張。独立検証は後段) | `SOC_BORDER_MIN_DIM`・`visit_w2_pattern`・`w2_values_col_major` を削除、`orthant_w2_values` (orthant 対角のみ) に置換。D/E 実測と整合: `D:` 丸め後 dense W² に負 Rayleigh 商 (b50000 400 ブロック中 30)、README: NT 正規化 inf/NaN で dense W² 全 378 エントリ非有限 |
| F1 | 表現無変更 (main の閾値ルーティングのまま) | — |
| F2 | `Q153_BORDER` 設定で d依らず border。**border 側の実装は main と同一** (ordering も pin のまま) | `cone.rs Blocks::new` の env 分岐 1 行のみ |

### 観点 3 — 補助変数の消去順序 (aux の位置)

| | 内容 |
|---|---|
| main | `amd_pinned_aux` (`kkt.rs:481`): aux を AMD 入力から**完全除外**し、末尾固定 (aux_u 列群 → aux_v 列群)。「aux は全 dz より後ろ」「aux_u は aux_v より前」を構成上満たす。候補 1 本のみ |
| R2 | 候補 2 本。**Pinned** = main と同一。Border 候補 = 真の border グラフで AMD → `aux_behind_last_dz` が「aux_u を当該錐の最後の dz 行の直後へ」「aux_v を aux_u の直後へ」を**強制** (誤位置の aux は anchor の直後に移動、他ノードの相対順不変)。2 候補の**厳密 nnz(L) を lockstep レース** (`FillCounter`: Liu の elimination tree、スライス 2¹⁶ 工作ごとに deadline チェック、先行側が完了したら劣位側は lower bound が超えた時点で打ち切り — コスト ≤ 約 2×勝者)。tie は Pinned |
| F1 | 無変更 (pin のみ) |
| F2 | 無変更 (pin のみ。全錐 border でも aux は末尾) |

R2 による数式レベルの健全性根拠 (commit 内 doc、実測付き): `aux_v` のピボットは
`−1 + 2eta²m`、`m` = head 行の逆ピボット (それまでの消去分)。aux_u 消去済みなら
`m = 1/(eta²(1+2w̄₀²))` で `w̄₀ ≥ 1` より負 (負側グループの要求符号を満たす)。
aux_v が先だと `m = 1/eta²` で **+1**、因数分解が破綻 (`SingularOrIndefinite`、
40 錐 d=64 で AMD 素の順序に対し測定)。aux が当該錐の dz 行より**前**だと
Schur 補完が dense `W²` を再構成してしまい、観点 2 の dense 丸め欠陥を再導入する
(`qcqp_ball_s2_b1000` @1e-10: aux 前 → NumericalError、aux 後 → Optimal、R2 実測)。

### 観点 4 — ordering (AMD 入力構築)

| | 内容 |
|---|---|
| main | AMD 入力は core ノード [dx, dy, dz] のサブパターン (aux 除外)。除外は**正しさの要求** (faer AMD は次数 > 10√total の dense node を全 sparse より後ろへ回す。aux_u を入れた `d=202` で `dx` 前 `dz` 後順序が 202/202 → 0/202 に反転し Newton 方向が O(1) ガベージ化 — main 側 sentinel 実測) |
| R2 | 上記 2 候補制 + 厳密 nnz(L) レース。閉形式の `(d,k)` 規則は測定と最大 6.5×乖離したため廃止 (旧 `d² ≤ 4k` 規則)。clique 化代替 (錐 dz 行を AMD 入力 で clique 連結) は AMD 入力が `Σd(d−1)/2` 本になり 1000 錐 d=256 で 4.1 s/+1.2 GB・nnz(L) 95M (border 候補 0.8 s/+50 MB/10.5M)、88 shape 中 55 で border 候補より 1.5×以上悪い → 除去。R2 実測 (本班未実測、第 3/4 段階で再検証): 88 shape で border 候補が厳密優 58 / 互角 5 / 劣 25 (最大 +8.3%)、CBLIB chainsing-1000-1/nql30/nql60/qssp30 で best と同 nnz(L)、pin は 1.5M–22M |
| F1 | 無変更 |
| F2 | 無変更 |

### 観点 5 — step 計算 (max_step の二次根)

対象は `f(t) = jdet(w+t·dw) = aa·t² + bb·t + cc`、`aa = jdet(dw)`、
`bb = 2(w•dw)`、`cc = jdet(w)` の最小正根 (最初のはみ出し step)。

| | 数式・挙動 |
|---|---|
| main | `smallest_positive_root` (`cone.rs:228`): 絶対判定 `|a|<1e-14 → linear`、`r± = (−b±√(b²−4ac))/2a` (naive 公式 — `b>0` で桁落ち、`b²−4ac` の単精度評価)。**係数スケール正規化なし**: w, dw を 2^±300 倍すると係数が 2^±600 → inf/0。過大側: 判別式 NaN → 根なし → cap を返す (制約を見失う)。過小側: `|a|<1e-14` で linear 誤分岐 → 根なし → cap。**境界上の点 (c=0 に丸め) の扱いなし** |
| R2 | `first_exit_step`: `c<0` または `c=0 かつ減少` → step 0 (境界上/外は 0 が exact 解)、`c=0` → 脱出根 `−b/a`、`c>0` で `a==0` **厳密**の場合のみ linear、それ以外は桁落ちなし対 `q = −(b + copysign(√disc, b))/2`、根 `{q/a, c/q}`。eps 床を全廃。**係数スケール正規化はなし** — inf/NaN 係数では None → cap (破綻は黙って cap)。cc は補償 `jdet` なので厳密内部点が `c ≤ 0` に丸められる ulp 帯は消える前提 |
| F1 | `root_stable`: 絶対床 1e-14 を**相対閾値** `eps = 8u(|aa|+|bb|+|cc|)` に置換 + dd/EFT 判別式 + 同じ `q` 公式。境界 `c ≤ 0` の exact 分岐は**なし** (負 cc は根が正側に出ないことで吸収)。**係数正規化なし**: 係数が inf になると eps=inf で分岐が壊れる (F1 のスケールテストは 2⁻⁶⁰ の下方向のみ実証) |
| F2 | 無変更 |

### 表の要点

- F2 と R2 の KKT 表現・aux 順序・ordering の変更は**同じ対象 (近境界の dense W²)
  に対する同一機序の一般化**。F2 は「d≥256 未満でも border を強制」、R2 は
  「dense を本番から除去 + ordering を厳密 nnz(L) レースで回復 + aux 順序の
  正しさ条件を明示」。
- R2 の演算方式 (観点 1) と step 計算 (観点 5) の変更は F1 と**同じ対象への別実装**
  (Dot2 vs EFT+exact-int、exact 分岐 vs 相対 eps)。F2 とは別機序。
- main の `smallest_positive_root` のスケール破綻 (2^±300) は R2・F1 **どちらも
  直していない** (§4-1 で正規化により次元非依存に修正する)。
- `nt_scaling` の `(ss/zz).powf(0.25)` 中間 overflow (`s=(2⁴⁰⁰,0), z=(2⁻⁴⁰⁰,0)` で
  比が 2¹⁶⁰⁰ → inf) は R2/F1/F2 どれとも無関係な残存欠陥 (§4-2)。

## 2. R2 のアプローチの機序判定 (F2 と同じ対象か別機序か)

1. **KKT 表現/ordering/aux 順序 (観点 2–4)**: F2 と**同じ対象・同一機序の拡張**。
   診断 E 班の実測では F2 (既存 border 強制) だけで既知失敗 4 セルを全救援、
   nnzL −58 % (b50000)、factorize 時間 −2 桁、RSS 約半減、成功対照非破壊
   (holdout・family・置換感応 8 セルで置換感応消滅)。R2 の追加 (always-border +
   ordering レース) はこの機序の一般化で、CBLIB 小型錐形状での fill 劣化を
   厳密 nnz(L) 比較で防ぐ機構。**採用方向**。
2. **max_step (観点 5)**: F2 とは別機序。診断 README の checkpoint 実測では
   反復 20 のステップ幅低下 (0.0014651 vs 0.91117) は「境界根の計算より前の
   Newton 方向」に生じており、根計算単独の救援効果は未実証。ただし main の
   根計算は (i) 2^±300 で制約消失、(ii) 境界点上で誤値 — 契約違反として
   §4-1 で修正する (R2 の exact 分岐 + q 公式 + 新規のスケール正規化)。
   F1 の相対 eps 分岐は床の相対化にとどまり (ii) を救わないため不採用。
3. **jdet/lorentz_dot (観点 1)**: F2 とは別機序・F1 と同対象。F1 単独は b100000 を
   冷開始で救援 (dense 軌道での jdet ulp 帯符号反転の消除) したが b50000/s3/b1k を
   救えず、exact-int フォールバックの発火は全 run 合計 **0/3,421,456 回** (D 実測)。
   nt_scaling は border/dense 共通の前段なので jdet 補償は border 化後も
   有効な独立対策。→ **Dot2 版を無 flags・常時採用** (§4-3/§4-4)、
   F1 の exact-int/dd 機械 (≈450 行) は発火実測ゼロのため不採用 (後方誤差境界が
   EFT でも満たされるという D の実測が代替根拠)。
4. **R2 の診断要素**: 53506d98 に env フラグ・静的床 (W2REG/ORTHREG 類)・特殊
   retry・問題固有閾値は**含まれない**。`SOC_BORDER_MIN_DIM=256` 床は撤廃側
   (dense ごと削除)。関連 sentinel (integration): `tests/conic_soc_border_sentinel.rs::
   qcqp_ball_s2_b1000_solves_to_1e10` (fixture `tests/fixtures/conic/qcqp_ball_s2_b1000.cbf`、
   oracle = cvxpy+Clarabel 再パース値)、R2 tests.rs の `aux_order_precedence_lockstep_and_schur_reproduce_w2`、
   `aux_behind_last_dz_enforces_precedence_and_is_stable`、`prefer_border_tie_goes_to_pinned`、
   `race_abandons_the_dominated_count_early`、`choose_ordering_picks_the_smaller_nnz_l`、
   `fill_counter_matches_naive_symbolic_elimination`、`candidates_factorize_without_escalation`、
   ignored `ordering_calibration_grid`。
5. **判定**: R2 を本番実装の骨格として採用 (F2 と同じ機序の一般化を包含し、
   F1 系の独立対策を flags なしで含む)。ただし R2 にも (a) max_step/nt_scaling の
   動的範囲破綻 (§4-1/§4-2/§4-4)、(b) ordering/aux/NT の契約文書化 (§4-3/§4-5/§4-6)
   の欠落があり、§4 で上書きする。F1 の stable kernel の採否は上記 3 のとおり部分採用
   (EFT dot の趣旨 = 補償 dot は採用、exact-int フォールバックは不採用)。

## 3. §4 残存問題への設計方針 (各項目 1 コミット・sentinel 付き)

1. **max_step スケール**: ブロック毎に `ŵ = w·2⁻ᵉʷ`、`dŵ = dw·2⁻ᵉᵈʷ`
   (e = 最大成分の frexp 指数、2 の冪なので丸めなし。subnormal には 2¹⁰²³ 段階積で
   到達) で正規化し、`aa/bb/cc ∈ |·| ≤ d` の帯で q 公式、根を `2^(ew−edw)` 倍で
   復元。次元非依存・床なし。sentinel: `w=(2^k,0), dw=(0,2·2^k)` の最大 step が
   k ∈ {−300, 0, 300} で 0.5 (main は ±300 で cap に化ける)。
2. **eta 4 乗根**: `σ` を 2 の冪に分解 (`σ=2^e`)、`jdet(σv)=σ²jdet(v)` で
   `s̄ = s̃/√ds` (σ 消去)、`eta = 2^((es−ez)/2)·√√ds/√√dz` (指整数 + 連鎖 sqrt、
   比率 2¹⁶⁰⁰ を作らない)。sentinel: `s=(2⁴⁰⁰,0), z=(2⁻⁴⁰⁰,0)` → `eta=2⁴⁰⁰`、
   `w̄=(1,0,…)`。
3. **Dot2 契約**: lorentz_dot の成立条件 (有限入力が同一長 n、結果の可表現性を仮定、
   誤差 `eps|値|+γ_n²Σ|x||y|`、相殺比 `≲1/(n²eps)` で値相対) と条件外入力
   (inf/NaN → 非有限伝播、compensated 項の overflow → inf) の定義挙動を doc に。
4. **NT 動的範囲監査**: nt_scaling の全中間量 (orthant `sqrt(s/z)`、`jdet`、
   `√jdet`、`s̄`、γ、`dot`、eta、`w̄₀±|w̄₁|`、border/`W²` 値の eta² エントリ) の
   overflow/underflow 経路を列挙・契約化、上記の σ 分解で必要十分範囲を修正。
5. **ordering 契約**: AMD は solve 全体で 1 回 (build 時)、O(n+nnz)、期限超過は
   identity fallback (有効性保持・品質のみ劣化、数値は health probe が担保)、
   faer 呼び出し自体は非中断 (粒度上限 O(n+nnz))。ordering レース導入時は
   スライス粒度 deadline + 期限後は計算済み Pinned を返す契約 (第 3 段階)。
6. **aux 消去順序と pivot**: 健全性条件 = 「各錐の aux_u/aux_v は当該錐の全 dz 行
   の後」「aux_v は aux_u の後」+ aux_v ピボット `−1+2eta²m` の符号条件。pin は
   構成上満たす。境界候補導入時は fixup + sentinel (R2 のテスト群を移植・強化)。

## 4. 第 3 段階 選択則の設計指針 (詳細と実測は `border_selection.md`)

`d ≥ 256` 型閾値の流用は禁止。設計:

- **表現の選択則は d では決まらない** — dense 材料化の健全性は
  `κ(W²) ≈ 4w̄₀⁴ ≲ 1/eps` に依存し、w̄₀ は反復ごとに成長する (d と独立)。
  静的パターン (skeleton/permutation/symbolic は solve 中固定) の制約下で、
  反復ごとの条件数切替はパターン再構築・再 symbolic を要求する。よって
  **常時 border** が原理基準からの帰結: 厳密算術で両表現は同一、f64 では border のみ
  が近境界で符号を保証できる (D 実測: dense 丸め後の負 Rayleigh 商は d=27 でも発生)。
- **計算量予測 (c3 系)**: dense は nnz Θ(d²·b)、因数化 Θ(d³·b) (b = 連結幅)。
  border は aux 2 列 + nnz Θ(d·b)、消去は rank-1 更新 Θ(d·b)。d ≥ 2 で
  border が漸近的に劣化しない側。小型錐多数 (CBLIB 型) での aux 列オーバーヘッドは
  ordering 品質問題に帰着 → 閉形式閾値の代わりに**厳密 nnz(L) lockstep レース**で
  問題ごとに Pinned/Border を選ぶ (測定不能性: R2 実測で `(d,k)` 規則は最大 6.5×
  乖離。閾値ではなく実測が正しい選択 oracle)。
- **境界スイープ実測** (第 3 段階、本番コミットで): qcqp_ball 系 d ∈ {小, 27, 大}
  相当で main (dense 経路) vs 本番 branch (border) の時間・nnzL・収束率を比較
  (`origin/diag/qcqp-153-bench` の `docs/investigations/issue153/l45/d, l45/e` の
  生成物・スクリプトを再利用。実行は本番バイナリで新規に)。
- 診断 flags (OTSPOT_Q153_*/Q153_BORDER/W2REG/ORTHREG/ladder 制限/静的床) は
  一切持ち込まない。feature flag でなくデフォルト動作 (経路選択の消去)。

## 5. 既知の未確定事項 (正直申告)

- R2 の nnz(L) 比較実測 (88 shape、CBLIB 4 例) は R2 commit message の申告値。
  第 3 段階で本番コミットから再実測して裏取りする。
- D 実測の exact-int フォールバック 0 回は E10/E11 (F1 on) run での発火回数。
  Dot2 (R2) と EFT+Neumaier (F1) の ulp 帯での優劣の直接 A/B は未実施 —
  採用する Dot2 の誤差境界は値相対で上記のとおり、残余リスク (真 jdet が
  eps²帯に沈むケース) は契約として「非有限 → probe 拒否 → NumericalError」に
  帰着する旨を doc に書く (症状隠し禁止: 緩和・床での昇格はしない)。
- 到達可能性: QCQP→SOCP bridge は 1 二次形式あたり `d = n+2` の錐 1 本
  (qcqp_ball b1000 で d=27 — 現行閾値未満 = dense 経路。b50000 以上で
  失敗表面化)。CBLIB cblib_socp の d 分布は ~3–100 (main doc 申告)。よって
  border 化は公開経路 (solve_cbf / qps_benchmark / py bindings →
  `solve_socp`) の全 conic 問題の数値挙動を変える — 回帰網は lib-only suite +
  受け入れサブセット + 対照で担保する。
