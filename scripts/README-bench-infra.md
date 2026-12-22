# issue 132 ベンチ基盤 — SOCP/QCQP 生成器・metamorphic 検証・規模 sweep

#121 計測 MVP (`README-measure-mvp.md`) の拡張として、錐 (conic) 系統の
既知の参照値と照合する。生成・変換・証明書検証は Python で行い、
求解には Rust の `solve_cbf` を使う。

## 構成

| ファイル | 役割 |
|---|---|
| `cbflib.py` | CBF (Conic Benchmark Format) の python 側 read/emit と円錐保存 metamorphic 変換。otspot-io cbf parser (`otspot-io/src/cbf/parser.rs`) が読むサブセットに限定 |
| `gen_conic_bench.py` | SOCP/QCQP 生成器 4 家族 + 独立オラクル (cvxpy/CLARABEL) manifest。規模は制約 nnz 予算 (`--scales`)。seed 導出は blake2b ダイジェストでプロセス横断決定論的。オラクル solve は worker サブプロセス化 (solve 内 time_limit + wall kill の 2 段、`--oracle-time-limit`)。`--verify` 相当の内部点検証既定 ON |
| `conic_verify.py` | CBF と dump の解から KKT 残差を再計算し、変換前の問題でも検証 |
| `conic_harness.py` | solve_cbf 実行 (measure_solve.py 経由) + 結果分類 + 計測バイナリ来歴 (sha256) |
| `run_conic_sweep.py` | 規模 sweep を 1 コマンド (生成→solve→JSONL/CSV/md 表)。`--jobs`/`--timeout` 明示 |
| `run_metamorphic.py` | 行・列置換 / 目的 scale / 制約 row scale の metamorphic 検証ランナー (FAIL 一覧) |
| `test_conic_bench.py` | 回帰テスト (stdlib; exit 0 = green。cvxpy があれば QR 意味論と変換の数値等価も検証。PR#151 P2 修正 6 件 + 横展開 1 件 + 2 巡目 N1-N3 の revert-fail テストを含む) |

## 問題形式と入力規約

otspot の conic 入力経路は CBF (`examples/solve_cbf`)。CBF の行は仿射式
`a·x + b` を円錐ブロックに纏めたもの:

* `L+` / `L-` / `L=`: `a·x+b ≥ 0` / `≤ 0` / `= 0`
* `Q`: 先頭行が head、残り tail で `head ≥ ||tail||₂`
* `QR`: 先頭 2 行 `u,v`、残り `w` で `2uv ≥ ||w||²`, `u,v ≥ 0`

凸二次制約 (QCQP) は rotated cone で**厳密に**表現する
(epigraph 同値 — `||Lx+m||² ≤ r` を `u=r, v=0.5, w=Lx+m` の QR ブロックへ)。
空 ACOORD + BCOORD 定数の「定数仿射式」行を使う (otspot-io / otspot IPM
ともに実測受理確認済み)。

家族 (すべて連続。MISOCP は対象外):

| 家族 | 形 | 規模の取り方 |
|---|---|---|
| `socp_ball` | k× `||A_i x + b_i||₂ ≤ d_i·x + e_i` (band sparse) + x≥0, min c·x | nnz 予算で n, k を決定 |
| `socp_portfolio` | `||F x||₂ ≤ t` (密ファクタ), simplex, リターン下限, x≤ub, min t | nnz ≈ k·n |
| `qcqp_ball` | k× `||L_i x + m_i||² ≤ r_i` (QR), x≥0, min c·x (負係数混在) | nnz ≈ k·d·bw |
| `qcqp_portfolio` | min `||L x||²` (QR epigraph), simplex + 制約 | nnz ≈ k·n |

## 使い方

```bash
# 1) sweep 1 コマンド (生成 → solve → JSONL/CSV/md、既定 scales 10^3-10^5)
python3 scripts/run_conic_sweep.py --suite-root data/conic_bench \
    --run-root bench_results/conic_sweep_run \
    --jsonl bench_results/conic_sweep.jsonl --jobs 4 --timeout 300

# 2) metamorphic (規模 ≤10^4 の基準問題 × 5 変換)
python3 scripts/run_metamorphic.py --suite-root data/conic_bench \
    --out-root bench_results/metamorphic \
    --jsonl bench_results/metamorphic.jsonl --max-scale 10000 \
    --jobs 4 --timeout 300

# 3) 生成だけ (オラクル値なし/検証スキップも可)
python3 scripts/gen_conic_bench.py --out data/conic_bench \
    --scales 1000,10000,100000 --seeds 1,2

# 4) 10^6 smoke 1 問 (予算指示: 家族 1 つ・seed 1 に限定)。gen は対象
#    ディレクトリの *.cbf を削除して manifest を書き換えるため、24 問
#    sweep とは別 suite ディレクトリを使う:
python3 scripts/gen_conic_bench.py --out data/conic_bench_1m \
    --scales 1000000 --seeds 1 --families socp_portfolio
python3 scripts/run_conic_sweep.py --suite-root data/conic_bench_1m \
    --run-root bench_results/conic_1m_run \
    --jsonl bench_results/conic_1m.jsonl \
    --scales 1000000 --seeds 1 --families socp_portfolio \
    --skip-generate --jobs 1 --timeout 600
```

## 厳格判定と手動 stress (#180)

| sweep の `--mode` | exit 0 の条件 |
|---|---|
| `smoke`（既定） | 選択した 1 問以上がすべて OK または NO_ORACLE。10⁶ 以上の生成は規模ごとに 1 問だけ |
| `crosscheck` | family × scale × seed 全件で有限の参照値（optimal または analytic）と目的値が一致し、Optimal |
| `strict` | crosscheck に加え全入力の manifest SHA-256 が実ファイルと一致し、重複なし。全証明書が元座標で合格 |

`--verify-certificate` は前二者でも追加できる。strict では常に有効。
exit 1 は求解失敗・目的値不一致・残差超過など。exit 2 は生成失敗・入力不備・0 件、
または crosscheck / strict の評価不備（参照値欠損、未検証の Optimal、計測欠損など）。
両方あれば 2 を優先し、各行の `result`、`solver_status` と `evaluation_errors` を併記する。
`--skip-generate` でも指定組合せを検査する。古い SHA なし manifest は strict 用に再生成する。
crosscheck の再実行には新しい `--run-root` を使う。

```bash
python3 scripts/test_conic_gate.py
python3 scripts/run_conic_sweep.py --mode strict --suite-root data/stress \
    --scales 1000,10000,100000,1000000 --seeds 1,2 --jobs 1 \
    --eps 1e-6 --timeout 1000 --mem-max 12G --oracle-time-limit 180
python3 scripts/run_metamorphic.py --suite-root data/stress --max-scale 10000 \
    --transforms perm,objscale2,objscale0.5,rowsscale2,rowsscale0.5,blockperm \
    --seeds 1,2 --jobs 1 --eps 1e-6 --timeout 1000 --mem-max 12G \
    --oracle-time-limit 180 --verify-certificate
```

crosscheck と strict は生成器の `--full-grid` を自動指定する。上の sweep は 32 問、
別実行の metamorphic は 16 問 × 6 変換。追加の `blockperm` は CON ブロックの
内部順を保ってブロック順を反転し、逆変換で等式双対の順も復元する。
#153 の `qcqp_ball_s2_b100000`（SHA-256
`b356d2eed73d118d436f318d1cbbc26ee91586ef72ff4da514d52b5cc71bbd33`、
過去に NumericalError）にも同じ判定を適用する。

Actions の **Conic stress** を手動起動すると、4 規模を順番に各 8 問ずつ strict で実行する。
各規模で生成・検証込み 190 分、ビルド・保存込み 240 分、各プロセスの仮想メモリ 12 GiB、
求解のメモリ要求 12 GiB。実効上限は JSONL の `scope_applied` と `effective_limit_bytes` で確認する。
失敗時も入力・ログ・dump・集計を生成済みの範囲で 14 日保存する。
4 成果物と 32 行の結果が揃わなければ部分実行とする。手動実行には変換試験を含めない。

## 参照値の根拠 (CROSSCHECK)

* オラクルは **書き出した CBF ファイルを再パース**したモデルに対する
  cvxpy + CLARABEL 解 (otspot の conic IPM とは独立系統)。生成器メモリ上の
  意図ではなく実ファイルを基準にする。
* 各問題は feasible-by-construction: 内部点 x0 を先に描き RHS/閾値を余白
  付きで設定。内部点の円錐厳密余白 >0・等式残差 ≤1e-9 を毎生成で実測
  (`--no-verify` で明示的に落とすまで既定 ON)。
* CROSSCHECK 許容差は manifest `crosscheck` に開示
  (rel 1e-4 / abs 1e-7。ランナー側 `--obj-tol-rel/--obj-tol-abs` と大きい側を
  採用)。otspot 側 eps=1e-6、clarabel 既定 tol と独立。
* オラクルの時間制約は実行中に強制する (`--oracle-time-limit`)。worker が
  CLARABEL の solve 内 `time_limit` を渡し、worker 全体も subprocess timeout
  (= limit + grace 30s) で kill する。solve 内で止まった場合は
  `oracle_time_limit_*`、wall 越え (time_limit が届かない経路) は
  `oracle_external_timeout_*` として区別して開示する (PR#151 P2-4)。
* 生成 seed 導出は blake2b ダイジェスト (P2-1)。同一 CLI 引数の生成物は
  プロセス・マシン横断でバイト一致 (PYTHONHASHSEED 非依存)。
* 計測バイナリの来歴 (sha256 / mtime / repo commit) を JSONL `_meta` に記録。

## 元座標の証明書検証 (#179)

生成済み suite に対して、両ランナーで `--verify-certificate` を
指定できる。既定では dump を取得せず従来の目的値比較を行う。

```bash
cargo build --release --example solve_cbf
python3 scripts/run_conic_sweep.py --suite-root data/conic_bench \
    --skip-generate --scales 1000 --seeds 1 --jobs 1 --timeout 1000 \
    --eps 1e-6 --verify-certificate
python3 scripts/run_metamorphic.py --suite-root data/conic_bench \
    --max-scale 1000 --seeds 1 --jobs 1 --timeout 1000 \
    --eps 1e-6 --verify-certificate
python3 scripts/test_conic_verify.py
python3 scripts/test_conic_dump.py target/release/examples/solve_cbf
```

各 solve で `<run-root>/<問題名>/verify-*/` を新規作成し、計測ログと
`solve_cbf --dump` の出力を保存する。metamorphic の run-root は
`<out-root>/runs`。JSONL の `certificate_dump` は今回の
`dump.txt.unscaled` の期待パスを示す。計測プロセスの時間には dump の
書き出しが入る。Python 検証はプロセス終了後に実行するため、個別の
`wall_ms`・メモリ上限・外部 timeout の対象外。

`_meta.options.verify_certificate` が真のとき、各行の `certificate` に
`verified`、`reason`、`eps`、`metrics` を記録する。独立検証は連続 CBF の
`Optimal` に限定する。欠損や非有限値、次元・status の不整合、許容差超過は
目的値が一致しても `CERTIFICATE_FAILED`。外部失敗や
`Infeasible`・`Unbounded` 等は既存分類を維持し、検証済みにはしない。
検証に合格した場合も目的値比較を行う。smoke で参照値のない場合の
`NO_ORACLE` は従来どおり単独では exit 1 にしない。
`--skip-variant-oracle` は CVXPY 再実行だけを省略する。
検証対象が空なら exit 2。

`--dump` 使用時の連続問題は CSV の目的値も binary64 に復元できる桁数で出力する。
検証器は binary64 として読み込んだ係数とベクトルの積を共通分母 2²¹⁴⁸ の整数で累積し、
積の丸めによる桁落ちを防ぐ。円錐の回転・ノルム・逆変換は浮動小数点演算であり、
判定は指定した許容差に対する数値検証に限る。

### 判定式

`metrics.solved` は求解した CBF での再計算結果。各比較 `a = b` は
`|a-b|`、`a ≤ b` は `max(a-b,0)` を絶対誤差とし、相対誤差は各比較で
`max(1,|a|,|b|)` で割る。各項目の最大値を `*_abs` と `*_rel` に記録し、
すべての `*_rel ≤ --eps` を要求する。参照値用の許容差は流用しない。

* `s,z` の L− の符号と QR の先頭2成分の直交変換を戻す。
  `primal` は `(x, Ax+b) = s` を検査する（自由な CON 行の dump は 0）。
  `primal_cone` は実際の値と s、`dual_cone` は z の所属を検査する。
  SOC は `||w||₂ ≤ t`、回転 SOC は `u,v ≥ 0` と `||w||₂ ≤ √(2uv)`。
* 最小化で σ=1、最大化で σ=−1 とし、`stationarity` は
  `σc = z_VAR + Aᵀ z_CON`、`equality_dual` は等式の `−y = z` を検査する。
  `p = cᵀx`、`d = −σ bᵀz_CON` に目的定数を加えて主・双対目的値を記録し、
  主目的値と CSV、`σp` と dump の目的値を照合する。
* `gap_abs = |p−d|`。相補性はスカラーごと、SOC・回転 SOC はブロックごとに
  `|sᵀz|` を求めて合計する。両項目の分母は `max(1,|p|,|d|)`。

metamorphic では JSONL の `transform` に実際の置換 seed または倍率を記録し、
係数の対応を照合する。行倍率 r、目的倍率 q（未指定は各1）に対し置換を戻し、
CON の s は 1/r 倍、CON の双対は r/q 倍、VAR の双対と目的値は 1/q 倍して
原本でも同じ判定を行う（`metrics.original`）。検証器は solver の残差値や
CVXPY の解に依存しない。CBF 読み込みと置換の再現には生成器と同じ
`cbflib.py` を使うため、その共通部分は手計算の fixture で別途確認する。

### 検証例（#132 評価 B）

上記の seed 1、規模 1000、eps 1e-6 の 4 問は証明書検査を通過した。
CVXPY の同じモデルを ECOS 2.0.14 でも解き、Otspot との目的値の相対差は最大 2.19e-7 未満。
Clarabel と ECOS はモデル変換を共有するため、変換自体は解析解と実際の dump で検査する。

5 変換を各問に施した 20 問は目的値がすべて一致した一方、証明書は 18 問が合格した。
行を 0.5 倍した `socp_portfolio` と `qcqp_portfolio` は元座標でも相対ギャップが
それぞれ 1.62e-6、2.71e-6 で、相補性も許容差を超えた。
この実行では metamorphic の終了コード 1 が正しい。外部 holdout は #178、
strict 判定と大規模 stress は #180 で扱う。

## 失敗の分類 (バグフロンティア 6 状態に寄せる)

`OK / CERTIFICATE_FAILED / OBJ_MISMATCH / NO_OPT_PROOF / NON_CONVERGED / SOLVER_TIMEOUT /
SOLVER_INFEASIBLE / PARSE_ERROR / UNSUPPORTED / EXTERNAL_TIMEOUT /
EXTERNAL_TIMEOUT_KILL / MEMCG_OOM / MEMCG_OOM_SUSPECTED / KILLED_SIGTERM /
KILLED_UNKNOWN / INTERNAL_ERROR / CRASH / MISSING_RUN / NO_ORACLE`
(solver 実行系のクラスは計測契約 v2 の run_class を素通し。証拠階層で
断定は実測証拠があるときだけ — scripts/README-measure-mvp.md「計測契約 v2」)

* 外部 timeout・memcg OOM・クラッシュは `measure_solve.py` の run_class を
  素通し (solver 側の出力が途中でも解を 0 埋めしない — null 規律)。
* 「解が出た (③) ≠ 収束した (④)」、TIMEOUT (⑤) ≠ 非収束 (⑥) を
  上のクラスで分ける。判定則は `conic_harness.classify` の docstring。
  分類表 (`STATUS_CLASS`) のキーは `SolveStatus` の Display 実文字列と
  厳密一致させ、Display に無い死キーを持たないこと
  (test_status_class_matches_solver_display が Rust 側から突合)。
* `NO_ORACLE` は「solver は Optimal だがオラクル値欠損で比較不能」のみ。
  solver 失敗 (NON_CONVERGED / SOLVER_TIMEOUT / SOLVER_INFEASIBLE…) は
  オラクル欠損でも失敗として exit 1 に反映される (PR#151 P2-2)。オラクル
  の有無自体は JSONL の `oracle_used` フィールドで別開示する。
* 生成失敗時は exit 2 とし、古い manifest を使用しない。
* 生成引数の先行検証: `--families`/`--scales`/`--seeds` は既存 suite の
  **削除・書き込みの前**に検証する (未知 family 名は候補表示付きで exit 2、
  非数・非正値も不可。不正な起動は既存 CBF・manifest を一切変更しない —
  PR#151 N1)。

## metamorphic 検証の意味論

| 変換 | 予測 optimum | 不変理由 |
|---|---|---|
| `perm` (行・列) | 基準値と同一 | 円錐保存置換 (Q/QR head 不動・tail 内部のみ、L 系は同種行间、列は全ブロック同時置換) は same-set 同値。**CON ブロック変換のみ** — VAR 側 Q/QR 円錐入力は reject 計上 (下記「既知の限界」) |
| `objscale(2 / 0.5)` | alpha 倍 | 目的関数の正スカラー倍 |
| `rowsscale(2 / 0.5)` | 基準値と同一 | K が円錐なので `α(a·x+b) ∈ K ⟺ a·x+b ∈ K` (α>0) |
| `seed` | 各 seed が各自のオラクル値に一致 | seed 横断で optimum は一致しない (別 instance)。検証主張は「どの seed でも solver は独立オラクルと一致する」= seed に依存する solver 不安定性の排除 |

変換後ファイルには otspot solve に加えて **変換換算オラクル** (cvxpy 再 solve)
を当て、`予測値 == オラクル値` も同時に確認する — harness (変換実装) 側の
バグと solver 側の FAIL を分離するため。FAIL 一覧は md サマリに出す。
harness 検証状態は 5 値: `OK / HARNESS_PREDICTION_MISMATCH / UNVERIFIED /
SKIPPED / TRANSFORM_REJECTED`。オラクルが値を返さなかった (cvxpy 欠損・
solve 失敗・time limit) 場合は無検証を OK にせず UNVERIFIED として exit 1;
明示的な `--skip-variant-oracle` のみ SKIPPED としてサマリに開示し exit 0
のまま (PR#151 P2-3)。変換自体が入力を拒否・変換後構造が不正の場合は
TRANSFORM_REJECTED (`result=TRANSFORM_UNSUPPORTED_INPUT` /
`STRUCT_INVALID`) の失敗記録として JSONL/md/exit に計上する — 黙って
除外して検証 0 件 green exit にはしない (PR#151 N2)。

## 実測の記録

**来歴**: PR#151 修正ラウンド (harness/生成器 commit b3ccf1c8..07b4775f)
で seed 導出を blake2b へ変更したため生成インスタンスが全て変わり、初回
実測表 (2026-12-04、旧 hash() seed) は**全数再取得で置換** (古い数値は
無効 — 以下が現行生成物の実測)。sha256 来歴も下記に再生成したもの。

環境・条件: worktree b132 / 上記 commit の harness、solve_cbf binary
sha256=7970a909267f7d09…、mtime 2026-12-01T11:46 (Rust 側は無変更)。
eps=1e-6、jobs=4 (1m smoke は jobs=1)、外部 timeout 300s (1m は 600s)、
許容差 rel 1e-4 / abs 1e-7 (manifest 開示値)。実行コマンドは上の「使い方」
1)2)4) と同一 (再現節と一致)。

* 規模 sweep: 4 家族 × {10^3, 10^4, 10^5} nnz × 2 seed = 24 問生成
  (生成失敗 0、oracle solve 合計 100.7s・最大 36.0s/問)。solve 段 184.3s
  (jobs=4) で **23/24 CROSSCHECK 一致・FAIL 1**:
  `qcqp_ball_s2_b100000` が otspot 側 **NON_CONVERGED** (status=
  NumericalError、23 iterations・solver 内 182.5s、外部 300s は未超過)。
  同一インスタンスのオラクル (cvxpy+CLARABEL) は optimal、otspot の最終
  目的値はオラクルに対し rel 2.1e-07 まで近付いてからの数値失敗 —
  solver 側の数値フロンティア事例として記録 (生成器の失敗ではない。
  seed 決定論化により決定論的に再現時確認)。OK 23 問の最大 obj_rel_err =
  4.4e-07 (許容差 1e-4 に対し 2 桁半の余裕)。最大 peak RSS 174 MiB
  (10^5 規模)。分類内訳 {"OK": 23, "NON_CONVERGED": 1}。
* 10^6 smoke (`socp_portfolio_s1_b1000000`、n 4001・制約 8247 行・
  nnz 992k・単一 SOC 次元 6445): **OK**、obj_rel_err 5.1e-08、wall 15.2s
  (jobs=1)、peak 185 MiB、iters 28。check_interior_point の 1-pass 化
  (P2-6) により **10^6 でも生成時内部点検証を実施済み** (conic_slack
  0.053 > 0、domain 最小 2.5e-4、L= 残差 8.2e-14)。オラクル solve 16.4s
  (worker サブプロセス経路。初回ラウンドでは実施できていなかった可行性
  検証がここに進んだ)。
* metamorphic: 16 基準問題 (≤10^4) × 5 変換 = **80 変換すべて予測変換と
  一致 (FAIL 0)**。変換換算オラクル (cvxpy 再 solve) も harness 検証状態
  {"OK": 80}・unverified=0 で 80/80 — otspot 側最大 rel_err 6.4e-07、
  オラクル側予測変換との最大乖離 6.6e-09 (29.4s、jobs=4)。

* 初回生成で表面化した harness 側の欠陥 (solver FAIL ではない。いずれも
  初回ラウンドで修正済み — 来歴として保持):
  (a) band 開始の格子化で制約から消える列 → 問題が真に非有界化
  (oracle=unbounded と otspot=Unbounded が一致し、生成器側と断定。
  commit 86716ff9 で修正 + 全列被覆 sentinel 追加)。
  (b) worktree での既定バイナリ解決失敗 (git 2.43 の未知フラグ rc=0 問題、
  commit 87cadfed)、(c) オラクルの非ベクトル化で 10^6 が未完 (0ab29b40)。
  生成器の修正はいずれも「症状隠し」ではなく原因側 (被覆・パス解決・
  計算量) への対処で、回帰テストが張ってある。

成果物 JSONL/CSV/md は `bench_results/conic_sweep.*`,
`bench_results/conic_1m.*`, `bench_results/metamorphic.*` (gitignored;
再現は上記コマンド 1)2)4) を順に — 2026-12-04 実測で合計 ~6 分
(sweep 4m49s・oracle 生成込み / metamorphic 30s / 1m smoke gen 24s+solve 15s))。

## 既知の限界・次ラウンド

* 二次参照オラクルは cvxpy/CLARABEL の単一系統 (環境の highspy 1.14 wheel
  には quadratic API が無く直接 solve 不能)。変換換算オラクルも同系統のため、
  metamorphic は「変換実装バグ」には感度があるが「manifest モデリング層バグ」
  には単独では非感度。サンプル数問を別系統 (scipy SLSQP + LP 下限サンドイッチ)
  で独立確認済み (rel_err ≤ 2.8e-10)。第 2 ソルバ系の導入は次ラウンド課題。
* `qcqp_ball` s2 b10^5 は otspot 側の数値フロンティア (NumericalError、
  上記実測)。外部 timeout 300s 未満で失敗が確定するため EXTERNAL_TIMEOUT
  とは区別済み。バグフロンティア調査 (otspot conic IPM 側) は #153 を参照。
* `socp_ball` b10^3 は原点角落ち (新 seed 導出後の optimum ≈ 3.4e-10 /
  7.5e-10、円錐が仕事をしない退化例)。qcqp_ball 相当の非退化化 (負係数混在)
  の移植は次ラウンド課題。
* 外部 holdout は [#178](../docs/evaluation-178/README.md) を参照。stress は手動起動。
* MISOCP (INT + Q) は本ラウンド対象外 (`check_cbf_structure` が明示 reject)。
* `perm` はブロック内のみを置換する。ブロック順の変更には `blockperm` を使う。
* **VAR 側円錐 (VAR block の Q/QR) は変換・オラクルとも対象外 — 明示 reject
  が方針** (PR#151 N2/N3)。`apply_permutation` は ValueError で拒否する
  (円錐保存置換は CON ブロック変換のみサポート。VAR 円錐に対して kind
  グループ化のみの列置換を当てると head が tail へ動き block を跨ぎ、
  偽 metamorphic FAIL の源になる — bot 実測で optimum 1 が -1 に化けた)。
  `cbf2cvxpy` もオラクル構築前に reject し、oracle worker は値を返さず
  `ORACLE_UNSUPPORTED_VAR_CONE` を返す (cvxpy の Soc で制約化する案は
  オラクルの正しさの証明負担が増えるため不採用)。VAR 円錐の head/block
  帰属を保つ置換群は対象需要がない (自前生成 suite は全て CON 形で VAR は
  L+/F のみ)。import 経路 (外部 suite) の VAR 側円錐入力は metamorphic
  で TRANSFORM_REJECTED / UNVERIFIED として失敗計上・exit 反映され、
  「OK」には絶対にならない。
* PR#151 の 10^6 規模は smoke 1 問のみ (通路確認)。solve 時間が预算を超過した問題は
  EXTERNAL_TIMEOUT として記録し、規模刻みは manifest から再選択できる。
