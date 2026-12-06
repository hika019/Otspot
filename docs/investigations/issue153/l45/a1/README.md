# issue #153 L4-A1/A3 — jdet f64評価 vs 厳密評価の因果チェーン全数実測 と b50000 失敗機序介入実験

日付: 2026-12-06 (JST)。branch `diag/qcqp-153-bench` (worktree
`/home/whisky/develop/Otspot-wt/m153`)、本報告時点コミット:
`22fa531e` (q153-progress 計装取り込み) → `93c4e6d6` (A-1 計装) →
`2b4673e7` (fmt) → `7cb5eddc` (A-3 W2REG フラグ)。push 禁止につきローカルのみ。
`patches/0001..0006` は `f52a1964..7cb5eddc` の format-patch。main への touch なし。

## 0. 結論要約

1. **因果チェーン「jdet f64 誤評価 → NT 非有限化 → W² 非有限 → KKT 全 rung 失効」は
   実在するが、発生窓は死ぬ反復 1 回に限定される**(b100000 it=22、s3_b100000 it=18、
   b1000@1e-10 it=22)。α 劣化 (stall; 基準 α<1e-2 初回) はその **1〜8 反復前**から始まっており
   (b100000: it14=8 前、s3: 4 前、b1000: 2 前、b50000=1 前。クラス F で短い。初版の
   「3〜7」は自表 §2 と不整合だったため R6 として訂正)、
   stall の発生原因と NumericalError の直接原因は**別の事象**として分離された (§2, §3)。
2. stall 窓 (α 崩壊開始〜死の 1 反復前) では **f64 jdet は全ブロック正、NT 連鎖は有限、
   KKT 実体行列は有限** (b100000 it=15〜21、b50000 全反復、s3 it=15〜17 で実測確認)。
   stall 中の f64 jdet 符号反転は**一度も観測されない**。死反復のみ jdet が ulp 帯に沈む。
3. 直接死因は 2 クラスに分かれた:
   - **クラス N** (b100000, s3_b100000, b1000): 死反復で張本人ブロックの f64 jdet が
     0 クランプまたは負反転 (厳密値は正: +1.41e-15 / +1.02e-15 / +6.46e-17 —
     q153-progress README の先行値と**ビット一致**)→ NT stage 1–2 (sqrt 定義域 /
     sqrt(0) 除算) で NaN・Inf → W² 上三角 **378/378 要素非有限** → [q153m-kmat]
     実体 KKT 非有限 378 → 全 rung 失効 → `factorize-none` → NumericalError。
   - **クラス F** (b50000): 反転も非有限化も**全反復で一度も起きない**
     (最小 jdet 6.97e-10、全 400–800 ブロック・全反復で det_w>0、KKT 実体有限
     maxabs 2.7e9)。死は `corr-solve-err`: 静的 LDL 系 rung が枢軸動的に死亡
     (f64ladder 全 δ=1e-10..1e-1 で SingularOrIndefinite、dd-ldl factor-err)、
     minres だけが affine probe を解け (rel_resid 4.8e-5) 同じ因子の corrector RHS が
     DidNotConverge。
4. A-3 介入行列 (§4) は b50000 について仮説 (i)(ii)(iii) を棄却し、(iv)「LDL/枢軸動態」を
   支持した: 同一数对象的な**border 表現に換えただけで Optimal** (0.9s)、W² SOC 対角へ
   の静的床 1e-6 でも Optimal (1.8s)、1e-8 では死ぬ。厳密 jdet (acc) は b50000 を救わない。
   逆に b100000 は acc (厳密 jdet) で Optimal (16 反復・9.4s) — **両問題は直接機序が異なる**。

## 1. 実験系と設計判断 (タスク A-1 の必須報告事項)

- 対象: 失敗 3 問 s2_b50000 / s2_b100000 / s3_b100000 (eps=1e-6)、小再現
  s2_b1000 (eps=1e-10)、成功対照 s2_b85000 (eps=1e-6)。各 2 回 (r1/r2)。
  **r1≡r2 は反復数・最終目的値・死反復が完全一致** (決定的、実行間ノイズ 0)。
- 計装 (`OTSPOT_Q153_L4_DIR`、`q153l4.rs`): 反復ごとに**全 SOC ブロック**(400〜800 個)の
  f64 jdet(s)/jdet(z)/head/tail/dist/NT 中間量 (s̄経由の dot, γ, w̄, η, det_w, W² 要素の
  非有限数, W² 最小固有値は 2x2 arrow 帰着 `a−√(a²−det_w²)`、対称性は
  `2 w_r w_c − det_w J` の構成よりビット単位成立) を本番と同一演算順序の診断ツインで
  再計算し、最初の非有限化段 `stage 1..8` とともに `blocks.jsonl` へ。**全ブロックの
  スカラー記録を全反復で取ったうえで**、f64 ビット列 (16 進) ダンプは
  (i) stage>0 のブロック、(ii) `jdet(s) ≤ 64·ε_mach·s₀²` の ulp 帯 population
  (dist 最小 64 個に上限)、(iii) dist 最小 8 個、(iv) 値に依存しない決定的
  疑似乱数 8 個/反復 (対照サンプル)。設計判断: スカラーは全数なので符号反転・
  非有限化の**見逃しは構造上なし**、ビット列は厳密再評価の必要のある ulp 帯と
  対照を網羅 (b100000 で 1 反復あたり 15〜30 ブロック、ログサイズ実測 ~10MB/問)。
- 入力復元: ダンプビット列から Fraction による厳密 jdet と 60 桁 mpmath NT 連鎖を
  再評価 (`a1_chain.py`)。「f64 誤符号 vs 厳密符号」の判定と、**60 桁では jdet>0・
  det_w>0・W² 正定値** (exact_w2_min_eig > 0) の対応表を `<prob>.<r>_exact.csv` に出力。
- KKT 実体行列の有限性・動レンジ: `[q153m-kmat]` (materialize δ=1e-10、非有限数・
  maxabs・最小非ゼロ絶対値) を全 factorize 呼出で記録。死因枝イベント
  (`factorize-none` / `aff-solve-err` / `corr-solve-err` / `alpha-nonprogress` /
  `converged`) は events.jsonl — corr/alpha 死枝は**それまで無記録で死んでいた**。
- 計測契約 (#156): solver 内部時間 = solve_cbf の time_sec 列、harness wall は
  独立計測 (両方 meta.txt)。RSS は `rssrun.py` (resource.getrusage 子高水位 =
  /usr/bin/time -v と同一指標。**/usr/bin/time はこのホストに未導入**で sudo 不可、
  cgroup peak ではない)。OOM kill は全 26 実行で観測なし (OOM 主張なし)。
  最大 RSS 181.6 MiB (b100000)。

## 2. 問題×反復 因果チェーン表 (要点。全行数は `*_chain.csv`)

`it, jdet(s)≤0 ブロック数, NT stage>0 数, 張本人(dist 最小=blame 勝者=argmin α),
kmat 非有限, α, 死イベント` の窓を抜粋:

| 問題 | stall 開始 (α<10⁻²) | stall 窓の状態 | 死反復 | 死の連鎖 (実測) |
|---|---|---|---|---|
| s2_b100000 | it=15 (α 1.3e-6)、16 で回復後 it=17〜21 で単調崩壊 (4.1e-3→4.0e-10) | jdet(s) 最小 2.1e-10→1.8e-14 (blk550)、**f64 で正のまま**・NT 有限・kmat 有限 (maxabs 2.2e9)。rung は equil-fast 通る | 22 | js: 1.78e-14→**0.0 クランプ** (厳密 +1.4135e-15) → stage2 → W² 378/378 非有限 → kmat 非有限 378 → 全 rung (factor/solve/unhealthy) → factorize-none |
| s3_b100000 | it=15 (α 7.6e-7) → it=17 (3.9e-11) | 同上 (blk656、js 4.66e-10→4.26e-14、kmat 有限 2.9e9) | 18 | js: 4.26e-14→**−7.11e-15 負反転** (厳密 +1.0179e-15) → stage1 → W² 378/378 非有限 → factorize-none |
| s2_b1000@1e-10 | it=20 (α 1.5e-3) | 同上 (blk7、js 4.36e-12→4.09e-14) | 22 | js→**−1.776e-15 負反転** (厳密 +6.462e-17) → stage1 → 378/378 → factorize-none |
| s2_b50000 | it=13 (α 1.5e-4) | **全反復で jdet>0** (最小 6.97e-10・dist 9.1e-11)、NT 有限、kmat 有限 (2.7e9)。it=13 で f64ladder 全 δ 失効し equil に escalate | 14 | 非有限化なし。minres が affine probe 可、corrector RHS `DidNotConverge` → corr-solve-err |
| s2_b85000 (対照) | stall なし (最終 α 0.55) | jdet 最小 3.1e-9 (ulp 帯の 5 桁上)、rung 全反復 f64ladder 一発 ok | — | it=15/16 ゲート通過 Optimal |

判読: 「jdet f64 誤評価→非有限化」窓 = **各問題とも死反復 1 回のみ**。死反復の前 1 反復では
jdet は正 (b100000: 1.78e-14 > 0) だが dist が ~1e-15 (頭部 ~7 の ulp 内) に入り、次の
ステップ更新で ulp 帯に沈む。**α 劣化は jdet が ~1e-12 (相対増幅 amp=ε·h²/jdet ~10⁻³) に
入った時点から開始**し、これは符号反転より問題依存 (実測 1〜8 反復) 早い。よって:

- **stall の発生原因**: 至至少 jdet の QR→SOC ブロックが壁に沿って μ と同時に下がり、
  境界距離が ulp 帯へ収束する過程 (fraction-to-boundary 根 ≈ jdet/|f'(0)| と
  Newton 方向の増幅 κ(W²)〜1e9–1e14) で α が抑制される。f64 jdet の符号そのものは
  まだ正しい。**b50000 はこの型 (反転不要)**。
- **NumericalError の直接原因**: クラス N は死反復の jdet 0/負化→NT→W²→KKT 非有限化、
  クラス F は有限だが枢軸が死んだ LDL/minres 系。両クラスとも張本人は dist 最小 =
  jdet 最小 = α argmin の単一ブロックで一致 (b100000 blk550、s3 blk656、b1000 blk7)。
  b50000 には単一の反転ブロックが存在しない (最小 jdet ブロックは it ごとに 60/66/293/297 が交替)。

## 3. b100000 と b50000: 同一原因か独立か (断定を避けた干渉実験による切り分け)

共通点 (実測): 中央経路上で QR→SOC ブロック 1 個以上が壁に距離 ~O(μ) で接近、
κ(実体 KKT) が stall 窓で 1e9→1e21 (q153m 既測) と発散、α が単調崩壊。
相違点 (干渉実験で確定): 死反復で jdet が ulp 帯に**到達する前**に死ぬのが b50000
(クラス F)、到達して反転/クランプするのが b100000/s3/b1000 (クラス N)。
介入の交差応答 — acc は b100000 を救うが b50000 を救わない、w2reg/border は b50000 を
救う — は**直接機序が独立**であることを示す。一方で両クラスの起点 (ulp-tight 着地 +
条件数発散) は共通であり、「同一構造条件、異なる致死枝」と判定する (後者への格上げには
§6 の識別実験が残る)。

## 4. A-3 介入成否表 (b50000、eps=1e-6。cold はコールドスタート、resume は it=13
チェックポイント再生 — resume-base の死反復・目的値は cold と一致し再生忠実性を確認。
※下表の it は solver 報告基準 (stdout.csv の iterations。初版は内部 0 起点 it を混用して
  1 ずつ小さく表示していた。R7 として報告基準に統一、生値の成否判定は不変)

| 介入 | 内容 (仮説) | 結果 | 判定 |
|---|---|---|---|
| acc | nt_scaling jdet を補償和に (i) | ✗ it=15 corr-solve-err (cold と同) | (i) 棄却 |
| wdet | W² の det_w を補償和に (i) | ✗ it=15 同型 | (i) 棄却 |
| acc+wdet | 両方 | ✗ it=15 corr-solve-err | (i) 棄却 |
| w2reg 1e-6 | W² SOC 対角に静的床 (ii)/(iv)/(v) | **✓ Optimal it=15, 1.8s** (obj −24.7883115、真値−24.788319 に対し相対 2.4e-7 歪み) | 因数化修復が致死を解除 |
| w2reg 1e-8 | 同上小 | ✗ it=15 corr-solve-err | 床の閾値感度 (W² 最小特異値 ~5e-10 帯との整合は §5) |
| θ=0.5 (cold) | ステップ余裕 (vi) | ✗ **it=35** corr-solve-err (生存 2.3 倍に伸びるが死ぬ) | (vi) 単独原因でない |
| f64only | 静的 ladder のみ | ✗ 2.2s で factorize-none it=13 | 静的 rung が死点 (iv) 支持 |
| border | W² を rank-1 border 表現に | **✓ Optimal it=15, 0.9s** | 表現 (=枢軸列) 依存 — (iv) 強支持 |
| resume-base | it=13 から無介入 | ✗ it=15 corr-solve-err (cold 再現 ✓ 忠実性) | 対照 |
| resume-acc | it=13 から厳密 jdet | ✗ it=15 corr-solve-err | 同一状態でも (i) 棄却 |
| resume-w2reg | it=13 から床 | **✓ Optimal 0.6s** | 死状態→介入一発で Optimal |
| resume-theta | it=13 から θ=0.5 | ✗ it=15 corr-solve-err | ステップ余裕では救えない |
| 対照 acc b85000 | 成功問題に厳密 jdet | ✓ Optimal 16 | 介入が成功経路を壊さない |
| 対照 w2reg b85000 | 成功問題に床 | ✓ Optimal 16 (obj 相対差 2e-9) | 同上 |
| 対照 acc b100000 | 失敗 (クラス N) に厳密 jdet | **✓ Optimal 16, 9.4s** | クラス N 直接機序を確定 |
| 対照 acc b1000 | 小再現に厳密 jdet | ✗ it=51 factorize-none | 反転を 1 箇所直しても別の ulp ブロックで死ぬ (q153-progress README の it=51 と整合) |

仮説表の結論: **(i) 有限だが不正確 W² による方向劣化 — 棄却** (b50000 の dumped
全ブロックで f64 det_w と 60 桁 det_w が 13 桁一致、acc 介入で死不変)。
**(ii) SPD 喪失 — 数学的意味では棄却** (全 26 実行・全ブロック・全反復で
exact det_w>0・exact W² 最小固有値>0。q153-progress の「負 Rayleigh 商」は
保存要素の丸め水準の話で成功対照にもある)。**(iii) KKT assembly 増幅 — 棄却**
(kmat 有限・maxabs ≤2.7e9、非有限化は死反復の W² 由来のみ)。
**(iv) LDL 不安定 — 支持** (f64ladder 全 δ 失効・dd 失効・minres probe のみ可・
f64only 即死・border 表現変更で生存・静的床で生存)。**(v) 正則化歪み — 部分的**:
既存の正則化は dx/dy 専用で W² 側に床がなく (kkt.rs の設計コメント)、この
「床の不在」が致死に効く。ただし W2REG の目的値歪み (b50000 で相対 2.4e-7) は
修正ではなく診断である — **本パッチは修正の提案ではない**。
**(vi) predictor→corrector 増幅 — トリガーではあるが原因でない** (同一因子で
affine RHS は解け corrector RHS だけ DidNotConverge。θ 介入で生存時間は伸びるが死ぬ)。

## 5. 数値の対応 (ペーパー計算と実測)

- 死反復の f64 jdet 値と厳密値は q153-progress README と完全一致
  (b100000: 0.0 vs +1.4134957176669318e-15 / s3: −7.105427357601002e-15 vs
  +1.0178662741928515e-15 / b1000: −1.7763568394002505e-15 vs +6.462098948779684e-17)。
  二進入力 Fraction 再評価 (`*_exact.csv` の relerr_js) は b100000 で **−1.0**
  (f64 評価が厳密値を 100% 喪失)、b1000 で −28.5、s3 で −8.0 — 桁落ちによる
  有効桁全消失が直接視認できる。
- stall 開始のしきい: 3 問題とも jdet ~2〜5e-12 (amp=ε·head²/jdet ≈ 5e-4〜2e-3)
  で α 崩壊開始、jdet ≤ ~4e-14 で α≲1e-9、死反復で ulp クランプ。
  b85000 は jdet フロア 3.1e-9 で停止し ulp 帯に一度も入らない。
- b50000 の W² 最小特異値 (60 桁) は it=13 で ~6e-10 (η² 比 5e-10)。床 1e-6 はこれを
  3 桁上回るが、床 1e-8 も序數上は上回っているのに効かない — 死んだ枢軸は W² の
  最小特異値そのものではなく、その逆数から始まる L 要素増幅の連鎖
  (q153-progress 実測: L 最大 1.27e264、有限 D 最小 1e-8 の次反復で +Inf) と見る必要が
  あるためと推定するが、この閾値感度の完全な説明は未達で §6 の識別実験に残す。

## 6. 残存仮説と識別実験

- H-A: stall 開始の一次因は「方向自体の f64 劣化」(q153-progress AMD 固定実験で
  it=20 dx 相対差 1.1) か「境界距離の ulp 帯収束による真の α 抑制」か。
  識別実験: it=19/20 checkpoint から**W² と KKT 求解だけを外部 80 桁 dense 求解器に
  置換**して α を再計算する (既存 stage ダンプで入力は揃う。twin 班の手段を
  b100000/s3 の stall 窓へ拡張)。完了条件: 高精度方向でも α が同じなら真の α 抑制、
  跳ね返れば方向劣化。
- H-B: b50000 の枢軸死の起源は W² 側か orthant W² 側か (orthw2 レシオ 1e14、W2REG は
  SOC のみ床)。識別実験: orthant 対角へ同等の床を張る診断フラグで w2reg と交差。
- H-C: クラス N と F は「dist が ulp 帯に到達する前に線形系が死ぬか否か」だけの差か
  (すなわち eps/RSS/rung 設定で連続的に移る同一現象か)。識別実験: b50000 eps=1e-5 で
  クラス F 死が消え、b100000 の死反復が早まる予測の検証 (q153m §2 のフロア計算の
  一般化)。b100000 に w2reg を掛ける交差応答も未実施 (§4 対照表の空欄)。
- 棄却済み (本追補): σ 式由来 stall、μ_aff 負化、orthant argmin 仮説 (q153m 済)、
  (i)(ii)(iii)、θ=単独原因。

## 7. 再現手順 (/tmp 参照なし)

```sh
# 0) ビルド (worktree m153, branch diag/qcqp-153-bench @ 7cb5eddc)
cd /home/whisky/develop/Otspot-wt/m153
export PATH=/home/whisky/.cargo/bin:/usr/bin:/bin
cargo build --release --example solve_cbf
# 1) 入力検証 (ハッシュは inputs_manifest.sha256)
cd /home/whisky/develop/evidence/issue153/l45/a1/inputs && sha256sum -c /home/whisky/develop/Otspot-wt/m153/docs/investigations/issue153/l45/a1/inputs_manifest.sha256
# 2) A-1 全数実行 (OUTROOT は任意の作業-dir; 入力・成果パスは run_a1.sh 内絶対パス)
OUTROOT=$PWD/out bash /home/whisky/develop/Otspot-wt/m153/docs/investigations/issue153/l45/a1/run_a1.sh
# 3) チェックポイント (stage) を含む r1 再取得は run_a1.sh の r1 行が Q153_STAGE_DIR を張る
# 4) 連鎖表・厳密再評価 (Fraction 厳密 jdet + 60 桁 NT 連鎖)
/usr/bin/python3 .../a1_chain.py OUTROOT/qcqp_ball_s2_b100000/r1 OUTROOT/out/b100000.r1
# 5) A-3 介入行列 (r1 の stage が存在すること)
OUTROOT=$PWD/out bash .../run_a3.sh
```

生ログ (blocks/iters/events.jsonl・trace・stdout/timev・b1000/b50000 stage
チェックポイント) は `rawlogs.tar.gz`。evidence コピー:
`/home/whisky/develop/evidence/issue153/l45/a1/`。

## 8. investigation-review 自己点検 (mathematical-review / experiment-design、実施後に記述)

層分離: 層 1 (入力側退化) は 40 桁 twin が OPTIMAL (q153m) で棄却済み、層 2 は
等価変換同値類 (q153m scaling_table と本追補 border/w2reg 交差) が層 3 と分離、
層 3 の所在は本追補で jdet cancellation → NT 連鎖 (クラス N) と枢軸動態 (クラス F)
に分解。数式↔コード対応表は q153r theory_report (cone.rs nt_scaling:331–365,
apply_soc:317–329, w2_values:458–495, kkt はしご:530–670) に付き、A-1 診断ツインは
同一演算順序で cone.rs 内に実装。ツイン↔独立 geo トレーサ突合 (b100000 r1):
dist 最小ブロックの選出が 23 反復中 22 反復で完全一致 (1 反復は同値タイ疑い)、
dist 値の絶対差 ≤4.1e-4 (両者の計測時点が反復内でずれるため厳密一致はしない —
選出とオーダーの一致までを証拠として使う)。機序の式は実測付き: α≈jdet/|f′(0)|
(fraction-to-boundary 根) は trace の jdet/amp/α 列で反復毎に成立確認、NT 致死式
(jdet(s)≤0 ⇒ sqrt 定義域違反) は死反復で実測。b50000 枢軸連鎖のみ式導出が未達 →
「機序特定」とは主張せず ( iv )「支持」どまり (§4)、識別実験を §6 に残す = L4 未達点の明示。
実験妥当性: 対照 (b85000・乱数代表ブロック・r1/r2 決定性 n=2)、介入の交絡制御
(resume 系は同一 it=13 checkpoint 由来で単一変数のみ変更、resume-base で忠実性確認)、
等価変換 (border) と非等価介入 (w2reg) の区別、独立オラクル (Fraction 厳密 jdet と
theory_report 式から独立実装の 60 桁 NT 連鎖 — 本番演算順序の写しでないことを明記)。
**Observer effect 申告 (未解決の相違を含む)**: 本追補の r1≡r2 は決定的 (完全一致)。
q153m の先行実行との対比では b50000 ✗it14、b100000 ✗it23、b85000 ✓it16 が一致するが
(数え方は solver 報告基準。§2 表の it 添字は 0 起点で b100000 の死=it22 相当)、
**s3_b100000 のみ死反復が 19 (本追補) vs 16 (q153m) と食い違う** (死クラス・目的値は
同型)。計装パッチ-stack 差分か計装自体の挙動変化か未分離 — 連鎖構造の結論
 (クラス N 死であること) は不変だが、iter 数の一致を以て「計装は無影響」とは
主張しない。統計的範囲: 試した問題 (s2 の b1000/b50000/b85000/b100000、
s3_b100000、seed 1 系列・eps 2 水準) のみ。
普遍化禁止の遵守: 「b50000 で反転なし」は b50000 のみ、「acc が救う」は該当問題のみと
し、全問題一般化は §6 H-C の識別対象として残した。主張区分 (観測事実=§2 表 /
実験に支持された推論=§4 判定 / 残存仮説=§6) は分離済み。
