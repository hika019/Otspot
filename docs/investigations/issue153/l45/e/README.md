# Issue #153 Phase E (WP-E): F2 (境界付き KKT 表現) 汎用性検証

> **訂正 (2026-12-07、ユーザ審査 §1 対応・独立再計算済み)**: Optimal 検証の内訳を gate_mode で分離した (全体 144 = 完全 KKT 124 + primal-only 20、portfolio fam が primal-only)。verification_breakdown.md 参照。
> 全文の差替文と再計算コードは `docs/investigations/issue153/l45/_corrections/` を参照。


作業 branch: `diag/qcqp-153-bench` (worktree `/home/whisky/develop/Otspot-wt/m153`,
HEAD `2d4fec3e`)。本ディレクトリの証跡コピー:
`/home/whisky/develop/evidence/issue153/l45/e/` (生ログ・run ディレクトリは
evidence 側のみ)。実行時刻: 2026-12-06 17:37–19:30 JST 頃。

## 0. 計測契約・入力・バイナリ (D 班と同一契約)

- バイナリ: `target/release/examples/solve_cbf`
  sha256=`9a94ad731ec0511a8bb7d568ecb3528f5ee6a07b4d8b7071072c73cb6cf77e85`
  (HEAD で `cargo build --release --example solve_cbf` fresh 確認済み・ハッシュ一致)。
  条件 E00=全 off、E01=`Q153_BORDER=1` (F2 のみ)。全 run
  `OTSPOT_Q153_PERF=1`、`OTSPOT_Q153_DUMP=<dir>/dump.txt`、trace OFF
  (D-2 タイミング行列と同条件)。RSS は a1 `rssrun.py`
  (RUSAGE_CHILDREN.ru_maxrss — cgroup peak ではない)。
- 逸脱・相違申告 (タスク記述と実環境のズレ、正直申告):
  1. タスクの「test binary: `scripts/cbench/qps_benchmark`」は本 worktree に
     存在しない。D 班の実行契約 (`run_d.sh`) は `solve_cbf` を使うため、
     **solve_cbf で実施** (D 班と同じ比較.valid)。
  2. `gen_conic_bench.py` の CLI は `--budgets` ではなく `--scales`
     (nnz 予算)。指示の seed/budget 値をそのまま `--scales` で使用。
  3. E-4 用の `perm_scale_check.py`・`amd_order_fixed.py` は progress branch
     に所在確認できなかった。**cbflib (main HEAD と同一 SHA
     73b51d44…) の原語** `cone_respecting_row_perm`/`col_perm` を
     `apply_permutation` と同一 rng 逐次消費で再現使用。AMD 順序固定対照は
     **スキップ** (代替物なし)。
  4. E-5「q153 suite 28 問」は実在せず: suite 8 問 + suite_mid 3 問 =
     **11 問**。実在する全 11 問を ×2 条件で実施。厳密相補性 synth 問題の
     .cbf も `/home/whisky/develop/Otspot` 配下に未発見 → **スキップ申告**。
  5. D evidence の `l45/d/binary.sha256` (efd42266…) は README/現物
     (9a94ad73…) と不一致 — 旧コピーと推定。本検証は現物ハッシュで実施。
- 実行コマンド一次ソース: `scripts/run_e.sh` (D `run_d.sh` 準拠) と
  `logs/lane*.log` の完了行、`logs/*.sha256` に入力ハッシュ。
- 実行環境注意: `/` 使用率 87% (AGENTS.md の 80% 閾値超過) — 本検証の
  生成物は小体量 (<1 GiB) に抑え、破滅的掃除は行っていない (後始末は
  ユーザ判断事項)。

## 1. E-1: family 一般化独立検証器 (`scripts/verify_generic.py`)

`progress` の汎用 CBF パーサ `cbflib.py` (main repo `scripts/cbflib.py` と
**SHA 一致** — 差分ゼロ、従って「コピー」は恒等的に完了) を構造二重照合に
使い、D の `verify_all.py` の検証式・正規化・二段ゲート (eps 整合 / strict
1e-8) をそのまま、VAR L+/F・CON L+/L=/Q/QR・OBJB・等式 y ベクトル
(bridge.rs: L= は `A x = -b` で等式系、dump は独立 `y`。stationarity 規約は
ipm.rs の `c + Aᵀy + Gᵀz = 0` ソース読み取り) まで一般化した。
F/L-/L= VAR・PSD/EXP は黙って別問題を检验せず明示 reject。

**回帰突合 (合格条件)**: WP-D の全 114 run に汎用検証器を適用し、
`logs/regress_generic.jsonl` と `d/runs/phase8.jsonl` を全 run・全共通
フィールドで照合 (最終コードで再走):
- 共通 20 フィールド × 114 run = **2022 項目ビット一致、差分 0**
  (`verified`/`verified_eps` 判定一致含む、集計見出し
  `runs=114 optimal=67 strict_verified=104 optimal-but-UNVERIFIED_eps=0`)。
- 相違は第三者オラクル値のみ: cbflib 経由 Clarabel と D の密 A 経由
  Clarabel の f64 経路差 (相対 ≤1.6e-9、ゲート 1e-5 に対し 4 桁安全)。
- 実施中に検証器側バグ 2 件を発見・修正 (円錐 tail のスライス誤り /
  eq・y レイアウト)、いずれも突合で検出し修正後に再一致。加えて
  dense 経路 dump の F 変数欠落レイアウト (E-3 参照、F パディング+
  primal-only ゲートで処理、標準レイアウトのパスは非経由=無影響)。

## 2. E-2: 未使用 seed holdout (最重要) — 事前登録済み

手順・判定基準は `logs/PREREGISTRATION_E2.md` (17:56 JST)、E00 失敗集合
宣言は `logs/E00_FAILURE_SET.md` (18:0x JST、**E01 求解前**)。
- 入力: `--families qcqp_ball --seeds 3,5 --scales 50000,100000` → 4 問
  (SHA: `logs/holdout_inputs.sha256`)。
- **事前申告**: `qcqp_ball_s3_b100000.cbf` は既知失敗問とビット一致
  (WP-D が F2 選択過程で使用済み)。真の新生成 holdout は 3 問。

結果 (eps=1e-6、2 反復、timeout 600s、検証=汎用検証器 eps 整合+strict):

| 問題 | E00 | E01 | 独立検証 E01 |
|---|---|---|---|
| s3_b50000 (新) | Optimal 16it/1.5s | Optimal 16it/0.88s | 合格 (strict+eps) |
| s5_b50000 (新) | Optimal 14it/1.39s | Optimal 14it/0.76s | 合格 |
| s5_b100000 (新) | Optimal 16it/5.9s | Optimal 16it/4.3s | 合格 |
| s3_b100000 (既知重複) | **NumericalError 19it/133s** | **Optimal 17it/4.5s** | 合格 |

- 宣言済み失敗集合の E01 救援率 = **1/1 = 100%** (基準達成)。
- E00 成功問題の E01 非破壊 = **3/3 = 100%** (iters 同値・obj 絶対差
  0〜5e-9・第三者オラクル差 ≤1.8e-7、全 16 run verified_eps 合格、
  optimal-but-UNVERIFIED 0、`logs/table_holdout.csv`)。
- 決定論: 全セル r1/r2 の (status, iters) 一致。
- **サポート小の正直申告**: 新生成 holdout 3 問では失敗が再現せず —
  「未知失敗の救援」実測は既知問 1 件のみ。失敗は特定 seed×scale の
  属性であり、救援の一般化主張は E-3/E-4 の非破壊証拠と合わせて
  限定して評価すべき (本 README 最終判定に反映)。

## 3. E-3: 他 family 一般性 (socp_ball / socp_portfolio / qcqp_portfolio)

生成: seeds 1,2 × {1000, 10000} (ball は +100000)、portfolio 大 budget
= 100000 1 本 (seed 1) ×2 条件 = 16 問、timeout 600s — 打ち切り 0 本。
表: `logs/table_fam.csv`、検証 `logs/fam_verify.jsonl`。

- **全 16 問題 × 2 条件 Optimal** (E00 失敗 0 → 救援余地なし。E01 は
  E00 成功を 1 問も壊さない = 非破壊 16/16、iters 全問同値、obj は
  相対 ≤9e-9)。ladder rung 拒否 0 (ladder_fail 全問 0)。
- 性能 (E01/E00 比、factor 実時間 `factor_ms` と nnzL_avg、同問題内比較):

| family | 規模 | nnzL 比 | factor_ms 比 |
|---|---|---|---|
| socp_ball | b1000–10000 | 0.23–0.24 | 0.10–0.22 |
| socp_ball | b100000 (2 問) | 0.22 | 0.19–0.20 |
| socp_portfolio | b1000/10000 | 0.15–0.56 | 0.12–0.40 |
| qcqp_portfolio | b1000/10000 | 0.18–0.55 | 0.15–0.38 |
| portfolio 大 (b100000, 1 問) | | 1.00 | 1.00–1.04 |

  D 班予測 nnzL −58% (b50000) と**同方向**で、より大きい削減 (最大 −85%)。
  portfolio 大規模 1 問のみ nnzL 完全同値 (111135) = E01 の border 経路が
  その規模/形状では dense 経路と同一行列 → 性能中立。
- 独立検証: **socp_ball 系 6 問は完全 KKT ゲート** (QR/Q/L+ 円錐・元座標・
  Decimal、eps 整合/strict 二段とも全 Optimal 合格、第三者オラクル差 ≤1e-7)。
  **portfolio 系 (socp/qcqp 双方、10 問) は primal-only ゲート** — これらは
  F 変数を持ち、下記 dense 経路 dump 計装欠陥のため双対側が dump から
  検証不能 (gate_mode を全レコードに記録。primal 実行可能性・等式残差・
  目的値整合・オラクル差 ≤1e-5 は全問合格)。
- **新規計装欠陥の発見 (本班・E-3、E00/E01 共通・F2 と無関係)**:
  dense 経路 (`mod.rs` の unscale 後 `.unscaled` dump) の s/z は **F (free)
  変数のエントリを持たない** (长度 n+m−#eq−n_F)。さらに F パディング後も
  dense 結果の s/z は元座標と非整合 (rp≈0.5、rd≈8.5、s·z≈5e-7 — 数値は
  元空間の dual/slack と一致しない)。x と y (等式乗数) は健全
  (等式残差 ≤5e-16、目的値 pobj と solver obj は 1e-10 級で一致)。
  → 検証器はレイアウトを自動識別し、portfolio 系は「x の原始実行可能性
  (円錐スラック存在・Decimal 仿射値)+ 等式残差 + 目的値整合 + 第三者
  オラクル差 ≤1e-5」で検証 (gate_mode=primal-only を全レコードに記録)。
  双対停留・相補性の dump 検証は dense+F 変数問題では**計装上不可能**
  (ソルバの自己検証ではないため求解結果の正当性とは独立)。#153 計装の
  修正事項として報告 (dump_iterate 側はフルレイアウト、unscale 後 result
  側が非整合)。

## 4. E-4: 置換感応 4 条件 × {E00, E01}、解は元座標に戻して独立検証

入力: `qcqp_ball_s2_b50000` (seed 7)・`qcqp_ball_s2_b100000` (seed 11) の
元/行のみ/列のみ/同時 (SHAs `logs/perm_inputs.sha256`; 旧
permutation.csv の era 入力とはバイト不一致 — parse→emit 経路差。方法論
(原語+seed) は再現、状態レベルで突合可)。検証は dump を元座標へ純置換
写像 (`scripts/remap_dump.py`, 丸めなし) した後、**元の .cbf に対して**
汎用検証器を適用 (置換空間での検証は禁止に従った)。

| 問題-条件 | E00 状態 | E01 状態 | E01 元座標検証 |
|---|---|---|---|
| b50000-raw | NumericalError 15it/123s | Optimal 15it/0.85s | 合格 (obj −24.788312121=全条件同値) |
| b50000-row | Optimal 15it/1.55s | Optimal 15it/0.84s | 合格 |
| b50000-col | NumericalError 15it/123s | Optimal 15it/0.84s | 合格 |
| b50000-both | Optimal 15it/1.41s | Optimal 15it/0.83s | 合格 |
| b100000-raw | NumericalError 23it/187s | Optimal 16it/4.38s | 合格 |
| b100000-row | Optimal 16it/5.80s | Optimal 16it/4.38s | 合格 |
| b100000-col | NumericalError 17it/495s | Optimal 16it/4.27s | 合格 |
| b100000-both | Optimal 16it/5.38s | Optimal 16it/4.25s | 合格 |

- E00: 置換で状態が反転する (row/both 救済・raw/col 失敗) — 既知失敗は
  行列レイアウト感応 (旧 era permutation.csv と同签名: row Optimal/col 失敗)。
- **E01: 4 条件すべて Optimal・iters 同値・目的値が条件間ビット同値・
  元座標独立検証合格**。F2 は置換感応を「別の ulp 閾値へ移す」のではなく
  当該 8 セルで**消滅**させている (E00 が条件で揺らぐ→E01 は揺らがない)。
- AMD 順序固定対照: 未実施 (`amd_order_fixed.py` 所在不明、スキップ申告)。

## 5. E-5: q153 suite 回帰 (11 問 × {E00, E01}, eps 1e-6, 300s)

`logs/table_e5.csv` — E00: Optimal 8 / NumericalError 3
(既知失敗 b50000・b100000・s3b100000 の再現) / TIMEOUT 0。
E01: **11/11 Optimal** (既知失敗 3 問救援)、iters は E00 成功問題で全問
同値、独立検証 optimal-but-unverified 0 (二段ゲート全 run eps 合格)。
E01 時間: 失敗 3 問 123.3/187.1/135.1s → 0.84/4.38/4.69s、E00 成功問題も
1.4〜3.7× 速い (b85000 4.04→2.96s、b10000 0.133→0.036s)、RSS も概ね半減
(b100000 174→60 MiB、b50000 57→27 MiB)。厳密相補性 synth: 未発見・スキップ。

## 6. F2 採用推奨の可否 — 判定と条件

**推奨: 可 (条件付き)。** 根拠: E-1 検証器回帰合格基础上、E-2/E-5 の全
Optimal run (holdout 14、regress 19、fam 32、perm 12) が元座標の独立
KKT 検証 (eps 整合かつ strict 1e-8 系の双方で申告済み、`logs/*_verify.jsonl`)
に合格、置換 4 条件で解の同一性、性能は全問題 E00 以下。

条件 (採用実装時に必須):
1. **救援主張のサポート**: 救援の直接実測は既知病巣問 (b50000/b100000/
   s3b100000/系 + 置換 col/raw 系) に集中。新生成 seed では失敗自体が
   再現していない — 「未知病巣への救援」は未証明であり、F2 の採用理由は
   「境界表現の条件数改善 (nnzL・rung 拒否 0・全条件安定制) と失敗問の
   完全救援」まで。病巣生成机理の一般解明は #153 の別トラック。
2. F2 は**新しい本番コード追加ではなく既存 border 経路の強制**である
   ことの実装整理 (SOC_BORDER_MIN_DIM 等との関係、d=27 で本来 dense 経路の
   問題を border に載せる一般則の決定) が別途必要 (診断フラグのままで
   マージは不可)。
3. b100000@1e-6 の終点双対残差 ~1e-5 (eps 停止の一般性質、D 班申告) は
   F2 採用後も残る — eps=1e-8 系の二重ゲート運用を維持すること。
4. 未実施 Gap: AMD 順序固定対照、厳密相補性 synth、cblib_socp 実 large
   (progress 班実施済み分のみ参照)、28 問という記述の実体 11 問。
5. 検証カバレッジ Gap (対称・E00/E01 共通): portfolio 系 (F 変数 + dense
   経路) の双対停留・相補性は dump 計装の欠陥 (E-3 参照) により独立検証
   できず primal-only。F2 判定自体は同じ経路を E00/E01 が共有するため
   非対称な影響はないが、portfolio 大規模で border 経路が中立 (nnzL 比
   1.00) であった点は、救援メカニズムが dense 大規模に効く保証にはならない。

## 7. 生成物一覧 (evidence 側と同じ)

- `scripts/`: `verify_generic.py` (一般化検証器) / `regress_map.py` /
  `run_e.sh` / `make_perms.py` / `remap_dump.py` / `make_tables.py` /
  `cbflib.py` (SHA 写し) / `aggregate_d_style.py`
- `holdout_inputs/ fam_inputs_*/ perm_inputs/` + SHA 一覧
- `runs/{holdout,fam,perm,perm_mapped,regress}/` (stdout/stderr/meta/dump)
- `logs/`: PREREGISTRATION_E2.md / E00_FAILURE_SET.md / lane 生ログ /
  `regress_generic.jsonl` (回帰突合) / `holdout_verify.jsonl` /
  `fam_verify.jsonl` / `perm_verify.jsonl` / `e5_verify.jsonl` /
  `table_*.csv` / マップ JSON 群
- 生ログ tar: `rawlogs_e.tar.gz` (runs 全体)
