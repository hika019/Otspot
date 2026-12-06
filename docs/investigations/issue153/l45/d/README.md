# Issue #153 L5-D: F1/F2 2×2 因子実験 (checkpoint + 全求解 + 独立検証)

> **訂正 (2026-12-07、ユーザ審査 §1 対応・独立再計算済み)**: 3 点訂正: (a)「E11≡E01 全セル同一」は**誤り** — 25/25 ペアすべてで数値が相違し、iters −1 (E11 速) が 8 セル、obj 相違 17 セル (「F2 が救援を吸収・否定的相互作用なし」はテスト済み cell 範囲の主張に留める)。border も nt_scaling と max_step で f64 jdet を通るため F1 の独立価値は残る (f1_scope.md)。 (b)「Optimal 67/67 独立検証合格」は d 集 (全て完全 KKT 検証、strict 不合格 2 件は verified=False と一致) であり、e 集計を含む全 Optimal 144 run では 124 完全 KKT + 20 primal-only (portfolio fam、dense dump の F 変数欠陥由来) の内訳 (verification_breakdown.md)。 (c) b50000「W² が PSD」は厳密 W²・厳密 jdet の主張として正しい。丸め後の格納 W² には負 Rayleigh が実在 (it13=60/it14=55 ブロック、Weyl 限界内の丸めノイズ)。progress branch の「400 中 30」はどの定義でも再現不能で**残存矛盾** (rayleigh_reconcile.md)。
> 全文の差替文と再計算コードは `docs/investigations/issue153/l45/_corrections/` を参照。


作業 branch: `diag/qcqp-153-bench` (worktree `/home/whisky/develop/Otspot-wt/m153`)。
本ディレクトリの証跡コピー: `/home/whisky/develop/evidence/issue153/l45/d/`
(生ログ tar.gz・全 run ディレクトリは evidence 側のみ)。

バイナリ: `target/release/examples/solve_cbf`
sha256=`9a94ad731ec0511a8bb7d568ecb3528f5ee6a07b4d8b7071072c73cb6cf77e85`
(`binary.sha256`)。入力 SHA256 は `inputs/`(新生成 b70000 含む)と
`../a1/inputs_manifest.sha256`。実行コマンドは `run_d.sh` / `run_stages.sh` /
`run_extra.sh` の中に完全な形で残っている。

## 実装 (診断フラグ内、1 候補 1 コミット、main 触れず push せず)

| 候補 | コミット | 内容 |
|---|---|---|
| F1 | `c65637cf` | `OTSPOT_Q153_F1`: jdet_stable = TwoProd(fma)+Neumaier+lo 再投入、後方誤差境界 err>\|j\| 発火時のみ dyadic exact-int フォールバック、EFT dot、境界根の q 公式 (disc は EFT/dd 評価、絶対 eps=1e-14→相対 8u(\|aa\|+\|bb\|+\|cc\|))。abs/clamp/固定 eps 追加なし。フラグ off では既存経路与え時にビット一致 |
| F2 | (既存 border 経路 + `Q153_BORDER` 強制フラグ、`22fa531e` で取済みの計装) | rank-1 境界付き KKT 表現を全 SOC に強制 (qcqp_ball d=27 は現行 SOC_BORDER_MIN_DIM=256 で本来 dense 経路) |
| 計装 | `bdbe127e` | `OTSPOT_Q153_PERF`: factorize 呼数/総時間/rung 内訳/nnzL avg-max を solve 毎 1 行 |
| H-B probe | `699bd3bf` | `OTSPOT_Q153_ORTHREG`: orthant W² 対角の診断専用静的床 (採用候補ではない) |

条件 E00=全 off、E10=F1、E01=F2、E11=両方。trace 割当の初版記述は
実運用 (run_d.sh) と逆だったので R4 として訂正する: 実際は **D-2 冷 run 全件
trace OFF、D-1 checkpoint run と `d2_ctl_*` が trace ON**。observer effect
対照は同一条件の `d2_ctl_*`(ON) vs `d2_*`(OFF) 比較であり、死反復・obj は
完全一致 (b100000 ✗23 / s3 ✗19、obj 一致) — **本バイナリでは trace 感応ゼロ**。
A1 の s3 死反復 19 vs 16 相違は trace 感応ではなく計装 patch-stack 差 vs
計装量差の未分離要因として、`eef02f35` (q153m 期) と `7cb5eddc` (a1 期) の
両バイナリで trace 同一条件 2 run の識別実験を保留 (レビュー R4)。

## 結果サマリ (L5 受入判定)

| 受入項目 | 判定 |
|---|---|
| 既知失敗 3 問 (b50000/b100000/s3b100000) @eps=1e-6 が収束 | **E01/E11 で達成** (E10 単独は b50000/s3 失敗) |
| 独立検証合格 | **達成** (Optimal 全 67 run、eps-整合ゲート 67/67、strict 1e-8 系は 65/67 — 例外 2 件は下記) |
| b1000@eps=1e-10 収束 | **E01/E11 で達成** (Optimal 21-22 it; it=50 転落は再発せず) |
| 成功対照 b85000/b70000 非破壊 | **達成** (4 条件すべて Optimal、iters 不変。obj 差 E00 比実測: b85000 E01/E11 −1.64e-6、b70000 E01 +1.0e-9 / E11 −5.33e-6 (絶対値)。合格基準=全 Optimal + iters 不変 + oracle_rel ≤ 1e-5。初版の「1e-12 オーダー内」は誤記、R1 訂正) |
| 個別/組合せ効果分離 | 下記 §効果分離 |
| **総合** | **F2 単独で L5 受入条件を満たす。F1 は補助 (b100000 を救うが単独では足りない)。** |

## D-1: チェックポイント再開 2×2

stage 記録: `run_stages.sh` (A1 の b1000/b50000 stage 再利用 +
b100000 it17/19/21、s3 it15/16/17、b1000 it15/17/20/21、b50000 it8/11/13 を
Q153_RESUME 方式で新記録)。再開時は checkpoint 実 delta を使用、
RHS・正則化・θ=0.99・収束判定・予算は固定。

| stage (eps) | E00 | E10 | E01 | E11 |
|---|---|---|---|---|
| b50k it8/11/13 (1e-6) | ✗15 / ✗15 / ✗15 | ✗14 / ✗15 / ✗14 | ✓15 / ✓15 / ✓15 | ✓15 / ✓15 / ✓15 |
| b100k it17/19/21 (1e-6) | ✗23 / ✗23 / ✓23 | ✓19 / ✓21 / ✗22 | ✓19 / ✓21 / ✓23 | ✓19 / ✓21 / ✓23 |
| s3 it15/16/17 (1e-6) | ✗19 / ✗19 / ✗19 | ✗17 / ✗52 / ✗29 | ✓18 / ✓19 / ✓20 | ✓17 / ✓19 / ✓20 |
| b1k it15/17/20/21 (1e-10) | ✗23 ×4 | ✗31/✗25/✗50/✗27 | ✓22/✓22/✓22/✓25 | ✓21/✓22/✓22/✓25 |

- ✗=NumericalError、✓=Optimal、数=終了 it。E10 の s3 ✗52 は ladder
  往復による反復水膨張 (475s)。
- b100k it21 の E10 ✗ / E00 ✓ の逆転は 1 反復手前からの軌道分岐
  (trajectory dependence) — F1 単独の安定性限界として申告。

### F2 first-flight 同等性 (`runs/f2_firstflight/`)

同一 checkpoint 状態 (b50k@it8) から dense(E00) と border(E01) を比較:
it=9 の alpha_aff/mu_aff/sigma/alpha/pres/dres/gap/orthw2/ladder/delta が
**すべて出力精度で一致**。相違は rel_aff 5.5e-13↔6.2e-13 と nrm_aff
3.54↔2.12 のみ — 後者は border が aux スラック空間を含むための定義差で、
物理更新 (alpha 経由) は一致。収束先は独立検証合格 (oracle_rel≤1e-5)。

## D-2: 初期状態から全求解 (各 2 回、決定論 24/24 ペア一致)

RSS=rssrun.py 計測 (getrusage 子高水位。/usr/bin/time -v Maximum resident と
同一指標。本環境に /usr/bin/time 未導入であることは a1 で申告済み、R10 として
記述統一。cgroup peak ではない)。
solver 内部秒 / wall 秒。

| 問題 | E00 | E10 | E01 | E11 |
|---|---|---|---|---|
| s2_b1000 @1e-10 | ✗23 / 11M / 0.025s | ✗32 / 11M / 0.029s | ✓22 / 11M / 0.003s | ✓21 / 11M / 0.004s |
| s2_b50000 | ✗15 / 56M / 121s | ✗14 / 56M / 120s | ✓15 / 26M / 0.79s | ✓15 / 26M / 0.87s |
| s2_b70000 | ✓15 / 70M / 2.47s | ✓15 / 69M / 2.61s | ✓15 / 38M / 1.72s | ✓15 / 38M / 1.83s |
| s2_b85000 | ✓16 / 86M / 3.83s | ✓16 / 86M / 3.96s | ✓16 / 49M / 2.96s | ✓16 / 49M / 3.01s |
| s2_b100000 | ✗23 / 174M / 183s | ✓15 / 174M / 51.3s | ✓16 / 60M / 4.35s | ✓15 / 60M / 4.24s |
| s3_b100000 | ✗19 / 130M / 133s | ✗16 / 130M / 475s | ✓17 / 62M / 4.61s | ✓16 / 62M / 4.48s |

因子化コスト (`OTSPOT_Q153_PERF`、r1):

| 問題 | 条件 | nnzL avg | factorize 総 ms | ladder rung | 拒否 |
|---|---|---|---|---|---|
| b50000 | E00 | 1 867 995 | 60 861 | 34 | 20 |
| b50000 | E10 | 1 867 995 | 60 425 | 24 | 10 |
| b50000 | E01 | 787 631 | 646 | 15 | 0 |
| b50000 | E11 | 787 631 | 650 | 15 | 0 |
| b100000 | E00 | 5 133 483 | 55 766 | 47 | 32 |
| b100000 | E01 | 2 956 682 | 3 704 | 16 | 0 |
| s3b100000 | E00 | 5 169 593 | 6 220 | 35 | 20 |
| s3b100000 | E11 | 2 960 347 | 3 810 | 16 | 0 |

**ordering 差の申告**: F2 は KKT を境界表現に組み替えるため行列が異なり、
AMD 順序・nnzL (b50000 で 1.87M→0.79M、-58%)・因子の支撐が変化する
(意図した効果。C3 実測依頼 D1–D8 の nnz O(d²b)→O(db) 予測と同方向)。
F1 は行列を変えないので ordering 不変。E00 と E01 の nnzL・因子は
同一問題でも別数列であり、性能比較は同問題・同条件内でのみ意味を持つ。

## 独立最適性検証 (Phase 8)

`scripts/verify_all.py` (拡張 `verify_kkt.py` ベース、mpmath 厳密算術)。
全 run の dump から元座標 (CBF 空間) で原始実行可能 (s=h−Gx)、双対停留
(c+Gᵀz=0)、原始/双対円錐所属 (rotated 座標マージン)、相補性 sz、
pobj/dobj/gap、CVXPY+Clarabel オラクル obj 差を同一式で検査。
rotated→標準 SOC 変換 head=(u+v)/√2, tail=((u−v)/√2, w) を両側で適用。

- Optimal 宣言 67 run / 全 114 run。
- **eps-整合ゲート**は層別閾値 (eps=1e-6 run での値。eps=1e-10 run は 1e-8 基準):
  inf-norm ≤ 100·max(1e-8, 20·eps)=2e-3 / rel-l2 ≤ 20·eps=2e-5 / 円錐 margin ≥
  −2e-3 / sz ≤ 10·eps·(1+|pobj|) / oracle_rel ≤ 1e-5。実測最大は rd_inf 1.1e-5、
  oracle_rel 2.7e-7 でいずれもゲートより遙かに厳しい側で通過。**67/67 合格**。
  (注・R3) verified_eps は非 Optimal run にも発動する参考値で、非 Optimal 47 run の
  うち 45 run が通過する (終点がルーズな inf/margin ゲートを満たすだけ)。**合格判定
  に使うのは Optimal 宣言 run に適用した上記鎖 (oracle_rel + sz + obj 一致) のみ**。
- strict 1e-8 系: 65/67。不合格 2 件は `d1_b100k_it21_E01/E11` のみ、
  rd_inf 1.03e-5/1.10e-5 (ゲート 1e-5 を僅少超過、oracle_rel 1.5e-7、
  残りは全通過)。同一セルの E00 終点も rd_inf 9.4e-7 と境界的にしか
  通っておらず、**b100000@eps=1e-6 の終点の双対残差 ~1e-5 は F2 固有で
  なく eps=1e-6 停止の一般的性質**として申告する (1e-10 run では 1e-8 系
  合格を確認)。
- オラクルは 6 問題全 Optimal (Clarabel 1.3.x)。高精度参照の桁数選択は
  c1 の収束確認 (60=80=120 桁一致) を引用し、本実験の新規参照は
  CVXPY/Clarabel (f64) + mpmath 再計算 30 桁で実施、新たな 80 桁参照は
  必要なかった (全判定がオラクル差 1e-5 ゲートで決着したため)。
- W2REG/ORTHREG 床 run は strict ゲート自体も通過する (obj シフト 6e-7 <
  strict obj ゲート 2.6e-5。初版記述は「eps-整合側にのみ合格」で実データと
  食い違い、R9 訂正)。不採用の理由はゲートではなく**obj が床分シフトする
  こと自体** (静的床 = 症状隠し危険領域、AGENTS 規約)。

## 効果分離

- **F2 (border) 独立効果**: 全 checkpoint・全冷問題で失敗 4 セル
  (b50k/b1k/b100k/s3) を救援。rung 拒否 0、factorize 時間を 2 桁短縮、
  RSS 約半減。成功対照非破壊。
- **F1 (EFT) 独立効果**: b100000 を冷開始・checkpoint 双方で救援
  (jdet の ulp 帯符号反転を消除)、ただし b50000/s3/b1k を救えず、
  s3 では ladder 水膨張 (475s) と b100k@it21 の逆転失敗あり。
  健常問題のコストは ±10% 以内 (b70000 2.47→2.61s、b85000 3.83→3.96s、
  ノイズオーダー)。
- **重複/相互作用**: E11 の結果は E01 と全セルで同一 (F2 が F1 の救援を
 吸収。否定的相互作用なし)。b1k@1e-10 で E11(21 it) が E01(22 it) より
  1 it 速い — F1 が border 上で轻微に正の寄与 (it 数レベル、obj は同値)。
- F1 フォールバック発火頻度: 全 run 合計 jdet 呼び出し 3 421 456 回、
  **exact-int フォールバック 0 回 (0.000%)**。a2b の 1.28% 予測は ulp 帯
  全域ベースの推定で、後方誤差境界 err>|j| は厳しく、EFT+Neumaier で
  発火しなかった。非有限入力 184 回は死反復以降の素通し (カウンタ記録)、
  線形根分岐 1 回。フォールバックの iter 時間コストはゼロ発火のため 0。
  **E10 の b100000 救援の成分帰属は未検証 (R2)**: E10 は jdet-EFT / det_w-EFT /
  根公式 (q+相対 eps) の 3 変更同時導入で ablation が無い。むしろ a1 の acc
  (jdet 厳密化のみ) が b100000 を救うことが jdet 成分の十分性側証拠であり、
  フォールバック 0 発火と「根公式限定帰属」は両立しにくい。識別実験 2 cell
  (b100k it15 resume × (a) 根公式のみ / (b) jdet-EFT のみ) を保留 — 「根公式だけ」
  の本番採用は誤りの可能性がある。

## 追加依頼 (1): LADDER_equilonly が b85000 を NumericalError it14 にする機序

`runs/x_equilonly_s2b85000` (trace 全開) と対照 `runs/x_ctl_b85000_traceON_fullladder`:

- 死点: it=13 (14 反復目) の factorize_with_retry で **equil rung 単一
  しか試行されず、それが失敗 → 代替 rung なし → None → NumericalError**。
  死の直前の KKT は maxabs 1.3e9、rel_dF=12 (前呼出から係数爆発)。
- 本件 (#153) との対比: 死の瞬間 nonfinite(x,s,z)=0、orthw2 比 ~6e5、
  dist_s 最小 3e-7 (**jdet の ulp 帯 ~1e-10 に一切入らない**)。
  b50000 型 (jdet 符号反転 → W² 爆発 → 枢軸連鎖) とは签名が異なる。
- 機序: 平衡 rung は rel_resid ~3.4e-6〜3.8e-6 の方向を返し続ける
  (健常 rung は ~1e-8)。その 1e-6 級方向誤差を 13 反復蓄積した軌道が
  KKT maxabs 1e9 状態に入り、平衡 rung 自身の健常性判定も落ちる。
  本番 f64 ladder は同じ iter (call15) で rel_resid 1.5e-8・amplif 3.4e-4
  の rung に直接成功し生存 (対照 trace で確認)。
- **判定: 独立**。#153 の jdet/W² 連鎖ではなく「equil-only 制約下の
  方向精度劣化→軌道ドリフト→rung 枯渇」。**別 Issue 分離案**:
  - タイトル案: 「OTSPOT_Q153_LADDER=equilonly 単一 rung 構成で b85000 が
    it14 NumericalError — 平衡 rung の残差 ~1e-6 が方向精度を劣化させ
    健常性判定まで落とす」
  - 再現: `OTSPOT_Q153_LADDER=equilonly /usr/bin/time -v
    target/release/examples/solve_cbf --eps 1e-6 <b85000.cbf>`
    (入力 SHA は a1 inputs_manifest、約 4 秒で NumericalError it14)
  - 初期仮説: equil rung の probe 合格閾値 (rel_resid) が甘く、单一 rung
    構成では代替解が無いままドリフトが進行。production の rung 多様性
    (f64 delta ladder) が唯一の安全弁になっている。equil rung の
    残差閾値・amplif 基準の再設定が論点 (診断専用計装側の問題であり
    production 症状ではない)。

## 追加依頼 (2): 残存仮説 H-B — b50000 枢軸死は W² の SOC 側か orthant 側か

`runs/x_{w2,orth,both}_1e-{8,6}_s2b50000`、`x_orth_1e-6_s2b85000`:

| 静的床 | SOC 床のみ (W2REG) | orthant 床のみ (ORTHREG) | 両方 |
|---|---|---|---|
| 1e-8 | ✗ NumericalError it15 | ✗ it14 | ✗ it14 |
| 1e-6 | ✓ Optimal it15 | ✗ it15 | ✓ Optimal it15 |

- orthant 側 (比 1e14 の成分) を 1e-6 まで床上げしても死は防げない。
  SOC 側 1e-6 のみ救援 (両方=左と同じ。支配変数は SOC 側)。
- **H-B 判定: 枢軸死の起源は W² の SOC 側に局在** (支持)。orthant 側は
  関与しない。ただし救援は床が ulp 帯を強制埋めることで起きており、
  obj が +6e-7 摂動 (w2_1e-6 obj -24.7883115 vs オラクル -24.7883121)。
  W2REG/ORTHREG とも**診断専用・採用候補_not**。本来の修正は F2 の
  表現修正 (床なしで救援・検証合格) である。
- b85000 に対する orth 床 1e-6 は Optimal を維持 (obj が床分 1.6e-6
  シフト — 静的床が解を動かすことを対照として明示)。

## Phase E (置換感応): 未実施

E11 が E00 を上回ったため実施資格はあるが、時間予算を D-1/D-2/検証に
優先したため**未実施**。同一バイナリでの 4 条件置換 (元/行のみ/列のみ/
同時) × b50000/b100000 は次班へ。足場として A1-era の
`docs/investigations/issue153/permutation.csv` (旧バイナリの同時/行/列結果)
と `scripts/` の切り出し方式が再利用可能。

## 生成物一覧

- `run_d.sh` / `run_stages.sh` / `run_extra.sh` — 全実行コマンドの一次ソース
- `runs/results.csv` — 全 114 run の状態/iters/obj/時間/RSS/PERF (ただし f1_* 列は
  aggregate.py の正規表現トークン数 bug で全行空 — R5。F1 カウンタは各 run の
  stderr.log 原本が正: 3 421 456 / 0 / 184 / 1 はレビュー側で独立再集計一致済。
  aggregate.py 修正と再生成+突合 assert を保留)
- `runs/phase8.jsonl` — 全 run の独立検証記録 (strict + eps 二段)
- `scripts/verify_all.py` (独立検証、CVXPY+Clarabel オラクル) /
  `scripts/aggregate.py` (results.csv 生成)
- `runs/f2_firstflight/` — border/dense 同等性 first-flight 記録
- `binary.sha256`、`inputs/` (新生成 b70000 の決定論生成ログ含む)
- evidence 側追加: 生ログ `rawlogs.tar.gz`、`patches/0001..0004`
  (本セッション 4 コミットの format-patch)

## レビュー対応記録 (2026-12-06、独立レビュー 条件付き承認)

レビュー全文: /home/whisky/.hermes/cache/scratch/rev153l45/review-report.md
(条件付き承認 — 主主張 5 点は独立再計算で悉く支持。以下が処遇)

| 指摘 | 内容 | 処遇 |
|---|---|---|
| R1 中 | 非破壊 obj 差「1e-12」が実測 1e-6 と乖離 | 本 README 訂正済 (実測値+基準明記) |
| R2 中 | E10 救援の単一成分帰属に ablation なし | 本文帰属を「未検証」に訂正。識別 2 cell 保留 (要 m153) |
| R3 中 | eps-整合ゲート記述が層別閾値と非 Optimal 発動を非申告 | 本 README 訂正済。verify_all.py docstring 追記は本番分離時 |
| R4 中 | trace 割当記述が run_d.sh と逆 / s3 19v16 未分離 | 本文訂正済。識別 2 run 保留 (eef02f35 vs 7cb5eddc) |
| R5 低 | results.csv f1 列空 (regex bug) | 本文に注記。aggregate.py 修正保留 |
| R6 低 | stall「3〜7 反復前」が自表と不整合 | a1 README 訂正済 (実測 1〜8、基準 α<1e-2 初回) |
| R7 低 | 介入表 it が内部/報告混在 | a1 README を報告基準に統一 (成否不変) |
| R8 低 | F1「off ビット一致回帰テスト」未確認 | F1 の本番分離時にテスト追加 or 文言削除 (diag 側は口頭保証と申告) |
| R9 低 | 床 run の strict ゲート記述 | 本 README 訂正済 |
| R10 低 | RSS 出所表記 (/usr/bin/time → rssrun.py) | 本 README 訂正済 |
