# issue 121 計測 MVP — known-solution 生成器と共通計測ハーネス

性能・メモリ・work counter の再現可能な baseline を取るための最小構成。
既存の `bench_parallel.sh` / `solver_bench.sh` は**使わず・変えず**に、独立の
ハーネスとして置く (既存 suite の挙動は不変)。

## 構成

| ファイル | 役割 |
|---|---|
| `gen_measure_mvp.py` | LP / QP / MILP の 3 系統生成器。既知解 (LP: 双対構成、QP: KKT 構成、MILP: DP オラクル / cover 双対証明) を `meta.json` に持つ。tier `ci`/`dev`/`full` × 3 規模 × 2 seed。`--verify` で独立オラクル再検証 |
| `measure_solve.py` | 1 solve を `systemd-run --user --scope -p MemoryMax=…` の専用 cgroup で実行。計測契約 v2 (issue 156): 終了検出は fork した測量子の blocking waitpid で `WALL_MS` は spawn→reap のみ。メモリは cgroup charge peak / reclaim 不能 charge / process maxrss を分離取得し、終了分類は実測証拠 (memory.events カウンタ・適用済み limit read-back・deadline 時刻整合) があるときだけ断定する。契約の詳細は下記「計測契約 v2」節 |
| `measure_baseline.sh` | suite の全問題を順次 (または jobs 並列) で solve し JSONL + 表を生成 |
| `measure_report.py` | ログ→JSONL レコード化 (`build`)、実行計画出力 (`plan`)、スキーマ検証 (`check-schema --require-all-ok`) |

計装 (すべて env ゲート、既定は無効 = 既存ベンチ経路にオーバーヘッドなし):

- `OTSPOT_ALLOC_STATS=1` — mimalloc ラッパ (`otspot-dev::allocstats`) が
  alloc/free の bytes・count を累計。`milp_solve` は `alloc_bytes:` 等のキー、
  `qps_benchmark` は `ALLOC_STATS:` 行で出力。
- `OTSPOT_MIP_WORK_STATS=1` — `mip::presolve.rs` の `build_rows` (ノード毎の
  CSC 全走査) の呼び出し回数・走査 nnz を `build_rows_calls:` /
  `build_rows_scanned_nnz:` として出力 (threads=1 で帰属確定)。
- `--solve-diagnostics` (qps_benchmark 既存) — IPM work counters
  (kkt_schur_builds 等) を JSONL の `counters` に全量残す。
- `milp_solve` の `parse_ms:` は常時出力 (既存 key:value 消費者は key 読み
  のため追加キーは無害)。

## 手動 baseline 手順 (1 本)

```bash
python3 scripts/gen_measure_mvp.py --tier full && \
bash scripts/measure_baseline.sh --suite-root data/measure_mvp \
    --run-root bench_results/measure_mvp_run --timeout 600 --ext-timeout 900 \
    --mem-max 12G --jsonl bench_results/measure_mvp_baseline.jsonl \
    --table-out bench_results/measure_mvp_baseline.md
```

- オラクル再検証 (`--verify`) は既定 ON (full tier でも秒オーダー。使い捨て
  実行のみ `--no-verify` で明示的に落とす)。旧 `--verify` フラグは互換のため
  受け付ける。

- 実行は 1 問題 = 1 外部 scope。worker scope (MemoryMax=4GiB) の memcg-OOM で
  偽 SIGTERM しないため、必ずこのハーネス経由で行うこと。
- 出力 JSONL は 1 問題 1 行。未取得項目は `null` (ゼロで埋めない)。
  区別される失敗 (v2 run_class。証拠階層は下記「計測契約 v2」):
  `EXTERNAL_TIMEOUT` / `EXTERNAL_TIMEOUT_KILL` / `MEMCG_OOM` /
  `MEMCG_OOM_SUSPECTED` / `KILLED_SIGTERM` / `KILLED_UNKNOWN` /
  `SOLVER_TIMEOUT` (solver 内部 timeout、status 側に記録) / `CRASH` /
  `INTERNAL_ERROR` (ランナー自体の失敗)。
- スキーマ検証: `python3 scripts/measure_report.py check-schema <jsonl>
  [--require-all-ok]` (CI の measure-mvp.yml と同じゲート)。

## CI スモーク (data/ 不要・生成器のみ)

`.github/workflows/measure-mvp.yml` が tier `ci` で
生成 → 18 問 solve → `check-schema --require-all-ok` を実行する。
user manager が無い環境では `measure_solve.py` は scope なし直接実行へ自動
降格 (rusage 側メモリ計測と終了分類は継続、memcg 系分類は scope 証拠を
要求するので発火しない)。契約 v2 の制御試験 (時間分離・OOM 証拠階層・
rusage 隔離・schema 互換) は `python3 scripts/test_measure_contract.py`
で、同 workflow が smoke と別に実行する。

## 計測契約 v2 (issue 156 — 修正・再基準化)

v1 (issue 121 MVP) のハーネスには性能評価を壊す 3 つの実測バグがあり、
v2 で修正した。旧 baseline (`bench_results/measure_mvp_baseline_20261202`)
との差分解釈は `docs/investigations/issue156/` の新旧対照表を使うこと。

1. **時間**: v1 は対象終了後 10×10ms の poll+sleep ループで cgroup を読み、
   その間 WALL に計上していた。no-op solve の wall 実測下限 ≥120ms
   (poll 量子 20ms + 後片付け sleep)。実 solve の wall_ms にも同量が
   加算される (旧 baseline qp_small wall=183ms / solver 実測 ≈71ms)。
   v2 は fork した測量子の blocking waitpid で終了を受け取り、
   `WALL_MS` = spawn→reap のプロセス wall のみ。終了後の収集
   (sampler join・cgroup 最終読取・rusage 取得・報告書込) は
   `MEASUREMENT_OVERHEAD_MS`、ランナー全体は `HARNESS_TOTAL_MS` として
   分離開証する (v1 の 10×10ms 収集は cgroup が reap 時に消えるため
   収得手ゼロも実測済み)。
2. **メモリ**: v1 の `PEAK_BYTES` は cgroup charge 高水位 (file cache 含む)
   と rusage maxrss の **異なる指標の max** で、row によってどちらの
   物理量か定まらない (`PEAK_SOURCE` で判別可能だが列としては混成)。
   v2 は `CGROUP_PEAK_BYTES` / `PROCESS_MAXRSS_BYTES` に分離し、異なる
   指標の max を二度と作らない。
3. **OOM 断定**: v1 は「設定した mem-max と peak ≥95%」で MEMCG_OOM と
   断定していた — scope 未適用・cgroup 未観測でも発火し得た。v2 は
   実測証拠があるときだけ断定する (下記の証拠階層)。

### run.env schema v2 (`RUN_ENV_SCHEMA=2`)

| キー | 意味 |
|---|---|
| `WALL_MS` | 測量子の spawn→reap。終了後 sleep を含まない |
| `MEASUREMENT_OVERHEAD_MS` / `HARNESS_TOTAL_MS` | 収集時間 / ランナー全体時間 |
| `POLL_INTERVAL_MS` | cgroup サンプリング量子 (既定 20ms) |
| `SCOPE_APPLIED` | 1=実 scope 適用 / 0=直接実行 (`--no-scope` または user manager 不在の自動降格) |
| `CONFIGURED_LIMIT_BYTES` / `EFFECTIVE_LIMIT_BYTES` | 指定 mem-max / cgroup から read-back した実 limit (未適用・未制限・観測不能は空) |
| `CGROUP_PEAK_BYTES` + `CGROUP_PEAK_STATUS` | charge 高水位 (file cache 含む) とその取得状態 (final=終了後読取 / sampled=実行中量子の下界 / unobserved) |
| `CGROUP_UNRECLAIMABLE_SAMPLED_BYTES` | memory.stat anon+shmem 高水位 (page cache を除く「プロセスが確保した量」近似) |
| `PROCESS_MAXRSS_BYTES` | 対象ツリー RSS 高水位 ∪ 測量子 footprint の上界 (下記意味論) |
| `OOM_KILL` / `OOM_ATTEMPTS` / `LIMIT_EVENTS` + `OOM_KILL_STATUS` | memory.events の oom_kill / oom / max カウンタ。Status=observed 時の 0 は「発生なしの確認値」、空は観測不能 |
| `EXIT` / `EXIT_SIGNAL` / `RUN_CLASS` / `OOM_EVIDENCE` | 終了コード / シグナル名 / 分類 / 分類に使った証拠 |
| `PEAK_BYTES` / `PEAK_SOURCE` | 互換フィールド: v2 では `PEAK_BYTES`=`PROCESS_MAXRSS_BYTES`、`PEAK_SOURCE=process-maxrss` 固定 |

`PROCESS_MAXRSS_BYTES` の意味論 (Linux 実測 proven、`scripts/test_measure_contract.py` が張る):
rusage 計測は fork 専用子で行うので runner 側の probe/過去 child は混入
しない。ただし ru_maxrss は fork 時の親 footprint (~10 MiB 台) を exec 経由
で伝播するので**対象ツリー RSS 高水位の上界**として読む (対象が実 solve で
それより大きければ対象の値そのもの)。ツリー内は同時 child の max・逐次
child の sticky max (Linux の ru_maxrss 意味論そのもの)。

### 終了分類の証拠階層 (SIGKILL 系)

- `MEMCG_OOM`: memory.events `oom_kill` ≥1 の実測のみ (断定)。
- `MEMCG_OOM_SUSPECTED` (推定): scope 適用下で events `oom`/`max` ≥1、
  または limit read-back 成功 + reclaim 不能 charge (優先) or charge peak が
  limit の 95% 以上。適用されていない制限では発火しない。
- `EXTERNAL_TIMEOUT_KILL` (推定): timeout wrapper 実在 + kill-after 期待時刻
  到達が死亡時刻と時刻整合する唯一の証拠。
- `KILLED_UNKNOWN`: near-limit と deadline が同時成立 (真に区別不能)、または
  証拠ゼロ。証拠不足を OOM/timeout に寄せない。
- 正常 exit でも scope 内 kill があれば `MEMCG_OOM`、limit に触れて生存
  完走した場合は `OK` だが `OOM_EVIDENCE=limit-pressure-recovered` で開証。

### 過去 JSONL の再解釈 (v1 レコードはそのまま読む)

JSONL の `schema_version` (欠落=1) で機械判別できる。v1 行の
`peak_rss_bytes` は max(cgroup charge, rusage maxrss) で、どの指標が採用
されたかは run.env の `PEAK_SOURCE` 側 にしか残っておらず (cgroup /
rusage / rusage>cgroup)、JSONL 自体には来歴フィールドがない。したがって
run.env を保存した実行では行単位で来源を機械的に特定できるが、保存して
いない baseline 行 (例: `measure_mvp_baseline_20261202` は run.env 未保存)
では「charge ∪ maxrss の max」としか復元不能 — charge 側には file cache が
載るので maxrss 上界ですらない。この列曖昧性そのものが v2 で廃止した
対象であり、v1 行と v2 行の peak を同列で比較しないこと。v2 行は
`peak_rss_bytes` == `process_maxrss_bytes` が `check-schema` で強制される。
v1 行の `wall_ms` は +100ms オーダーのハーネス由来下限を含む前提で読むこと
(solver 側の parse_ms/solve_ms は無影響)。


## 生成器の正解値の根拠

- LP: `c = Aᵀy` 構成なので `{Ax=b, x≥0}` 上で目的値は恒等的に `yᵀb`。
  `x0 > 0` が実現可能かつ complementary slackness を満たす。行ペアは
  support 同一・係数非比例 (比例検出 presolve に潰されないための意図設計)。
- QP: `c := -(Q x0 + Aᵀλ0)`, `b := A x0` で `(x0, λ0)` が KKT 点。Q の SPD は
  対称化後の行優対角から保証する: 対称行列の行和は格納 upper 側だけでなく
  鏡像の lower 側 entry も含むため、生成器は `diag_i = R_i + margin`
  (`R_i` = 対称化 off-diag 行和、`margin` = 2.5·bw·1.0、根拠は
  `gen_measure_mvp.py` の定数ブロック) で置く。Gershgorin により固有値は
  すべて `[q_ii − R_i, q_ii + R_i]` の和集合に入り `q_ii − R_i = margin > 0`
  だから `λmin ≥ margin > 0` (同時に `κ(Q) ≤ 1.8`、n・bw によらず有界)。
  生成時 `--verify` が (a) 書き出した entry からの行優対角再導出と (b) banded
  Cholesky の無 fixup 通過の二重チェックを行う。回帰テスト:
  `scripts/test_gen_measure_mvp.py` (実 baseline シードで対称化行優対角を主張
  — 旧実装は upper 側のみ数えていたため revert で決定的に fail)。
- MILP knapsack: 生成器が有界ナップサック DP (二分分割) で厳密最適値を計算。
- MILP cover: 全行 dual `y=1` が双 feasible (各列のコスト ≥ 被覆行数) ⇒ LP 下界
  k、pair 列でコスト k の被覆が構成可能 ⇒ 最適値 = k。capping 行により
  identity 解は排除され B&B に仕事が残る。

## 計測規約 (レビュー follow-up で確定)

### swap 無効での計測

`measure_solve.py` の scope は `MemorySwapMax=0` (swap 無効) で attach する。
swap を許可すると (1G でも) MemoryMax 超過が swap 退避に逃げて `MEMCG_OOM`
分類が発火せず、OOM 規律が緩むことが実測で確認されたため (1G cap 下で
footprint 1.5G が生存 exit 0)。超過は即座の cgroup kill になる。
**互換注記**: `bench_results/measure_mvp_baseline.jsonl` の既存 LP / MILP 行
(commit be03128b 計測分) は `MemorySwapMax=1G` 下の実測である。それらの
peak / run_class と swap 無効化後に計測した行を直接比較する際は、peak が
swap 分だけ低く出た可能性があることを考慮すること (QP 行は swap 無効で
再計測済み)。

### 計測バイナリの識別 (baseline 成果物)

- JSONL の `commit` フィールドの意味は **計測ビルドの HEAD** — その solve を
  実行したバイナリを build した時点の `git rev-parse HEAD` レポート時値。
  ツリーが dirty のままビルドした成果の数值は commit では識別できないため、
  baseline 計測は必ず working tree clean・commit 済みの HEAD でビルドした
  バイナリに対して行うこと。
- Rust ツリーの識別の書き方: 成果物側は `commit` (SHA) + `branch` 参照情報。
  対話・報告で Rust 側ソースを指すときはこの commit SHA で指す。Python
  ハーネス側のみの変更でバイナリが同一の場合は、JSONL 上の `commit` は
  「計測時にチェックアウトされていた HEAD」であり、その場でビルドした
  バイナリがどの commit のソースかはビルド記録側で担保する。
- commit 表記だけでは dirty 判定・バイナリ同一性検証ができない。計測バイナリ
  自体の sha256 を成果物に記録する予定 (issue 132 で導入)。それまでは上記
  「clean ツリーの HEAD からビルド」運用が規律の担保。

### QP 系統の residual pf/df/gap が null の意味

`qps_benchmark` は収束時残差 (`pf= df= gap=`) を結果テーブル行の note として
のみ出力し、既知解なしの CHECKED[no_ref] 経路では残差行自体が出ない。
そのため baseline JSONL の QP 行は `residual.{pfeas,dfeas,gap} = null` が
**正常値** (計測不可を 0 で埋めない null 規律)。既知解アーティファクトでは
受容判定を残差ではなく `known_objective` との一致 (`obj_rel_err` ≤
`--obj-tol`, `obj_match`) で代替する。null を見たら「未計測」であり
「残差ゼロ」ではない。

### 時刻分解能 (µs) と既存消費者

`qps_benchmark` / `bench_qplib` の `PARSE_DONE` / `SOLVE_DONE` 行は小数 6 桁
(µs 分解能) の秒を出力する (milp_solve 側の `parse_ms:` 等 µs キーと分解能を
揃えた。旧 %.2s/%.3s では parse_ms/solve_ms が 10ms/1ms 量子化されていた)。
既存消費者の確認済み無影響: `bench_parallel.sh` は `^(PARSE_|SOLVE_)` 行を
集計から除外 (`scripts/bench_parallel.sh` awk フィルタ)、`solver_bench.sh` は
これらの行を消費しない (`PARSE_ERROR` ステータス語のみ)、生の行フォーマッタ
を解釈するのは `measure_report.py` のみで小数桁数に依存しない。CI
(measure-mvp.yml) が smoke ログの µs 分解能を grep ゲートで張っている
(`[0-9]+\.[0-9]{4,}s`。%.2s/%.3s への revert では成立せず red)。

### 系統別再生成・部分再計測

`--families` は `measure_report.py` の `plan` / `build` 双方が同じ意味論で
受け付ける (baseline の該当 family 行だけを作り直す運用)。系統をまたいだ
行の引き継ぎ (据え置き) は JSONL 行のマージで行う: 再生成・再 solve した
family の行のみ新計測分に置換し、他 family の行 (計測時 commit を含む) は
そのまま残すこと。

## 拡張: SOCP/QCQP・metamorphic・規模 sweep (issue 132 第 1 ラウンド)

conic 系統の known-reference ベンチ (CBF 生成 + cvxpy/CLARABEL 独立オラクル
manifest)、metamorphic 検証 (行・列置換 / 目的 scale / 制約 row scale / seed)、
規模 sweep ランナーは **`scripts/README-bench-infra.md`** を参照。本 MVP の
harness (measure_solve.py の scope + 分類、null 規律) を共有するが、
`bench_parallel.sh` / Measure MVP workflow / 本 README の計測手順は
無変更・独立 (新スクリプト追加のみ)。
