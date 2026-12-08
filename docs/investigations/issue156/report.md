# issue 156 — 計測契約 (measure_solve / measure_report) の修正・再基準化

作成: fix/measure-contract-156。対象: `scripts/measure_solve.py` /
`scripts/measure_report.py` / `scripts/conic_harness.py` /
`scripts/run_conic_sweep.py` / `scripts/test_measure_contract.py` (新規)。
契約文書の一次ソースは `scripts/README-measure-mvp.md`「計測契約 v2」節。
本ファイルは実測事実・新旧対照・再現手順の記録。

## 0. 診断 (旧ハーネス v1 の実測バグ)

issue 121 MVP のハーネス (HEAD 85dd0e06 の v1) に対する実測実験
(`.claude/skills/bug-frontier` の手順。実行は coordinator プロセス外で実施)。

| # | 実験 | 実測事実 |
|---|---|---|
| E1 | no-op 対象で WALL_MS 下限 | v1 ≥120ms (20ms poll 量子 + 10×10ms 終了後 sleep)。v2 相当路径 ≈1-11ms |
| E2 | 終了後の cgroup 読取 | `--collect` は reap と同時に cgroup を除去。終了後のリトライ読取は 50 回中 0 回成功 (ENOENT/ENODEV)。v1 の 10×10ms sleep は収得手ゼロ・時間汚染 ≥100ms のみ |
| E3 | timeout 終了コード | deadline で TERM 死 → 124 / TERM 無視 + kill-after → 137 / 自己 KILL → 137 / 自己 TERM → 143 (wrapper 内外で 137 と -9 の両表現) |
| E4 | rusage probe 混入 | 同一プロセスで `systemd-run true` probe を reap すると RUSAGE_CHILDREN.ru_maxrss に 11520 KiB 残る。fork 直後の子では 0 から開始 (混入なし) |
| E5 | ru_maxrss 伝播 | fork 時の親 footprint は exec 経由で子に伝播 (fork+exec・posix_spawn 双方で実測)。測量子 footprint ≈9-12MiB は下駄として残る → PROCESS_MAXRSS_BYTES は上界契約 |
| E6 | 複数 child | 同時 3×120MiB → maxrss ≈129-150MiB (合計でなくツリー max)。逐次 150→30MiB → 159MiB (sticky) |
| E7 | file cache | tmpfs 書き込みは anon ではなく shmem に charge。charge peak は cache を含むためプロセス RSS と大きく乖離 (実測 cg=261MiB vs rss=11.9MiB) |
| E8 | memory.events | `oom` (発火) と `max` (hard limit 衝突回数。kill 直前の reclaim storm で数十回) は `oom_kill` より先に立つ。実 OOM kill で `oom_kill=1` |
| E9 | 95% 閾値 flake | 実 OOM 5 回のうち proximity サンプリングが 95% 閾値を下回ることがある (sub-tick の charge 急増 + reap で counter 読み逃し)。E8 のカウンタを分類に入れないと KILLED_UNKNOWN に落ちる (実測 flake) |
| E10 | systemd-run 起動コスト | scope 起動 ≈30ms (WALL に含まれる対象起動オーバヘッド。no-scope 比較で分離) |

## 1. 修正内容 (計測契約 v2 / RUN_ENV_SCHEMA=2)

設計方針・キー一覧・証拠階層・過去 JSONL 再解釈則は
`scripts/README-measure-mvp.md`「計測契約 v2」に正式化。実装上の要点:

- **ランナー構造**: coordinator (probe 等の非計測作業) + fork された測量子
  (Popen 1 つ + blocking waitpid + cgroup sampler thread 20ms)。E2/E4 に
  より、終了後 sleep は WALL から消え、probe 混入は構造的に排除される。
- **時間**: `WALL_MS` = spawn→reap。収集 = `MEASUREMENT_OVERHEAD_MS`、
  ランナー全体 = `HARNESS_TOTAL_MS`。
- **メモリ分離**: `CGROUP_PEAK_BYTES` (+状態) /
  `CGROUP_UNRECLAIMABLE_SAMPLED_BYTES` (anon+shmem) / `PROCESS_MAXRSS_BYTES`。
  互換 `PEAK_BYTES` は maxrss の同値コピー (`PEAK_SOURCE=process-maxrss`
  固定)。異なる指標の max は廃止。
- **分類の証拠階層**: SIGKILL を oom_kill / oom / max / limit read-back /
  near-limit / deadline 時刻整合の組合せで分類。証拠なし断定禁止
  (`classify_exit` 純関数 + `check_record` の JSONL 側対称ゲート)。
  E8/E9 により memcg イベントカウンタを推定証拠に追加 (v1 の「95% 閾値で
  MEMCG_OOM 断定」は廃止し、実 OOM の取りこぼし flake はカウンタ側で受ける)。
- **conic 系統**: `conic_harness.solve_one` / `run_conic_sweep` の CSV 列を
  分離フィールドに更新 (混成 `peak_rss_bytes` 列を CSV から除去、JSONL 側は
  互換コピーとして維持)。

## 2. 検証 (制御試験)

`python3 scripts/test_measure_contract.py` (10 テスト、stdlib のみ。
CI `measure-mvp.yml` が full suite とは別に実行)。代表数値:

- 時間分離 (no-scope, reps=5): no-op wall 10.0ms / 10ms 対象 20.4 /
  50ms 60.8 / 100ms 111.0 / 1000ms 1010.3 — wall-fixture 差 ≈10ms、
  収集 overhead は 31ms として分離表示 (WALL に混入しない)。
- timeout マトリクス (E3 の全経路): 124→EXTERNAL_TIMEOUT、
  TERM 無視+kill-after→EXTERNAL_TIMEOUT_KILL、自己 KILL (scope 未適用・
  limit 未適用)→KILLED_UNKNOWN、自己 TERM→KILLED_SIGTERM、
  wrapper なし exit 124→CRASH。
- 実 cgroup OOM ×5 (256M cap / 512M 確保): v2 実装で確定 5 / 推定 0
  (oom_kill カウンタ実測)。counter を読む経路を落とすと推定/unknown に
  退化することを実験 E9 で確認済み。
- 証拠ゼロ実行 (`--_cgroot` で cgroup 視覚不能化 + 実 OOM): KILLED_UNKNOWN
  (v1 なら設定値 256M と peak で MEMCG_OOM 誤断定)。
- file cache: tmpfs 256MiB 書込で cg_peak=261MiB / proc_rss=11.9MiB に
  分離 (v1 なら 261MiB が「peak」になる)。
- rusage 隔離: coordinator で 200MiB 子 を reap しても
  (`OTSPOT_MS156_TEST_HEAVY_PROBE_MB`) 計測値は無混入 (v1 は混入)。
- multi child: ツリー max / sticky 高水位の契約通り (E6)。
- classify_exit 純関数 20 例 + JSONL check_record ゲート (証拠なし断定・
  混成互換・未適用 limit・v1 行素通し)。

回帰 (既存消費者): `test_gen_measure_mvp.py` 6 緑、`test_conic_bench.py`
全緑 (run_class 素通し・CSV 列変更を含む)。

## 3. 新旧対照 — 同一バイナリ A/B (ハーネス差の分離)

対象: HEAD 85dd0e06 バイナリ (main `target/release`、旧新で同一) を
旧 `measure_solve.py` (HEAD 版コピー) と新 v2 で交互実行。eps=1e-6 /
timeout=600 / threads=1 / mem-max=12G / ext-timeout=900。

### 3.1 短時間問題 (reps=5、min/median)

| problem | old wall min/med (ms) | new wall min/med (ms) | Δmed | old PEAK (MiB, source) | new proc_rss (MiB) | new cg_peak (MiB) |
|---|---|---|---|---|---|---|
| qp_small_s1 | 203/203 | 84/90 | -113 | 47.0 (rusage>cgroup) | 47.0 | 43.0 |
| qp_medium_s1 | 427/427 | 316/325 | -102 | 89.0 (rusage>cgroup) | 89.0 | 85.0 |
| qp_large_s1 | 1140/1161 | 1048/1061 | -100 | 161.0 (rusage>cgroup) | 161.0 | 157.4 |
| milp_small_s1 | 649/649 | 549/551 | -98 | 13.0 (rusage>cgroup) | 11.9 | 8.7 |

- wall 差 ≈100-113ms は solver 実時間と無関係に全 row へ一律加算される
  ハーネス由来の下駄 (E1)。old 側 wall に対する寄与は短問題ほど大きく、
  qp_small で 113/203 = 56% (旧 baseline の wall=183ms では同下駄が 62% を
  占めていた)。
- 短問題の old wall は 10ms 量子で量子化 (203/427/649 がほぼ完全再現)。
  poll 由来で old 内でも ±20ms の階段がある。
- メモリは milp_small_s1 が典型: v1 の 13.0MiB は rusage 側の値だが
  同一バイナリの v2 実測 maxrss=11.9MiB と 1.1MiB 差 (E4 の probe・
  poll ループ由来混入)。cgroup charge (8.7MiB) は別物理量で、v1 の
  単一列ではこの区別が失われていた。

### 3.2 長時間問題 (lp_small_s1、solver ≈230s)

old (reps=3) wall min/med = 229554/231449ms、new (reps=2) = 229167/229867ms。
Δmed = -1582ms に見えるが、solver 自体の実行間ばらつきが ±2% (old 内でも
229.5-234.4s) あり、-100ms のハーネス差はノイズに埋もれる (solver 支配の
row では相対 <0.1% — v1 の wall 水増しは絶対値 ~0.1s で、長時間 row の
判定を壊すのはむしろ短時間 row 側であることが分かる)。

メモリ: この row では old PEAK_SOURCE=cgroup (charge 79.6MiB が採用側)。
v2 実測は proc_rss=78.0MiB / cg_peak=83.4MiB に分離 — v1 単一列の 79.6MiB は
どちらの再現値でもない混成値であった。

再現: `docs/investigations/issue156/ab_harness.sh` (§5)。

## 4. 再基準化

### 4.1 #121 measure_mvp full tier — 完了

条件: main repo クリーン HEAD 85dd0e06 バイナリ / jobs=1 / timeout 600 /
ext-timeout 900 / mem-max 12G / eps 1e-6 / MemorySwapMax=0。
成果物: `tables/baseline_156.jsonl` / `tables/baseline_156.md` (18 問、
`check-schema` 18 records OK)、新旧対照: `tables/baseline_121_oldnew.md`。
旧 baseline は `bench_results/measure_mvp_baseline_20261202`
(commit be03128b 計測・MemorySwapMax=1G 混在 era)。

| 観察点 | 結果 |
|---|---|
| 短時間 row の wall | qp 全系・milp_small で Δwall -87〜-167ms。§3 の同一バイナリ A/B が示したハーネス定数 (-98〜-113ms) と整合 (例 milp_small_s1: 旧ハーネス×新バイナリ 649ms → 新 baseline 535ms = -114ms) |
| 長時間 row の wall | lp/milp の 600s 台 row はsolver 支配で差はノイズ範囲 (±1.2s 内)。内部 timeout 記録 (status=Timeout) は無変化 |
| 合計 wall | 5476.8s → 4841.4s。ただしこれは (a) ハーネス -100ms×18 と (b) be03128b→85dd0e06 の solver 変更 (#153/#154 系) の合計で、内訳は下の 2 row のsolver 挙動変化が主因 |
| solver 挙動変化 (ハーネスと無関係、注記) | lp_large ×2: 旧は 600s 内部 timeout に到達せず 900s 外部 kill (EXTERNAL_TIMEOUT) → 新バイナリは 600s で内部 Timeout 記録し exit 0 (run_class=OK)。milp_medium: s1 が Timeout 600s→Optimal 189s、s2 が Optimal 211s→Timeout 600s に反転 (B&B 挙動変更。obj_rel_err 8.00e-03 は同じ値が seed 間で行き来しており、#121 ラウンドの「判定反転」とは性質が異なる。solver 側 issue として別途注視) |
| peak 分離の実証 | lp_small_s1: 旧 mixed 92.6MiB vs 新 maxrss 81.3MiB、差 11.3MiB ≈ probe (`systemd-run true`) footprint 11.25MiB — E4 の混入が旧 baseline 数値に実際に載っていた。charge (cg) は全 row で別値として分離記録された |
| 分類 | 18/18 OK (process 正常終了)。solver 側 Timeout は status 側に記録 (契約通り run_class に潰さない)。OOM/kill 系はゼロ |

### 4.2 #132 conic sweep — 完了

旧 sweep 成果物が worktree 整理で残っていないため、#132 系は
**同一 suite・同一 solve_cbf (85dd0e06) での新旧ハーネス直接 A/B** を行った。
条件: 既定 grid (4 family × 3 scale × 2 seed = 24 問)、jobs=4、timeout 120、
mem-max 12G。新ハーネス sweep → 旧ハーネス sweep (`--skip-generate` で
同一 suite 再利用) の順で逐次実行。対照表: `tables/conic_132_oldnew.md`、
成果物: `tables/conic_sweep_156.{jsonl,csv,md}`。

- result / objective 一致 24/24 → ハーネス差が solver 結果に無干渉である
  ことの対照実験を兼ねる。
- wall(old−new) = +68〜+123ms (median +99ms) — §3 と同じハーネス定数が
  conic 系にも一律に載っていたことの確認。
- 分類: 新旧とも 24/24 OK。OOM counters observed 18/24 (全て 0 = 張力ゼロの
  確認値)、not-observed 6/24 は wall ≈30ms の超短 run (scope 生成 ≈30ms と
  初回サンプルの競合)。**旧ハーネスは同じ run に sleep で 122ms の wall を
  作って「観測」していた** — 水増しで得た観測と、正直な観測不能の対比そのもの。
- 混成 peak の実証: b1000 群の旧値 13.0MiB は new 分離値 (rss 12MiB /
  cg 0〜12MiB) のどちらでもない異指標 max で、scope 内包範囲 (systemd-run
  exec 以降) と maxrss 伝播 (測量子 footprint) の差がそのまま数値差になった。

### 4.3 再基準化の结论

- 短時間問題の wall は「solver 実時間 + ≈10ms」に収束し、v1 系の
  「wall ≈ 実時間 + 100〜120ms」水増しが baseline 表・README 性能表・
  issue 121/132 の全数値比較から除去された。
- メモリは 3 指標 (process maxrss / cgroup charge / reclaim 不能 charge) が
  別列で記録され、旧 mixed peak との復元不能な連続性は §5 の再現手順で
  切り分け可能。
- OOM 断定は実測証拠制約となり、制御試験 (視覚不能化 → KILLED_UNKNOWN、
  実 OOM → oom_kill カウンタ確定) と実 sweep (24/24 で張力ゼロ確認) の
  両面で検証した。

## 5. 再現コマンド

```bash
# 制御試験 (data/ 不要。scope 依存 2 テストは user manager 必須)
python3 scripts/test_measure_contract.py

# 同一バイナリ A/B (旧ハーネス v1 を改修前 HEAD から復元して実行)
git show 85dd0e06:scripts/measure_solve.py > /tmp/old_ms156.py
OUT_DIR=/tmp/ab156 bash docs/investigations/issue156/ab_harness.sh 5 2

# #121 再基準化 (main repo の HEAD クリーンビルドバイナリ使用)
bash scripts/measure_baseline.sh --suite-root data/measure_mvp \
    --run-root bench_results/measure_mvp_run_156 --timeout 600 --ext-timeout 900 \
    --mem-max 12G --jobs 1 --bin-dir /home/whisky/develop/Otspot/target/release \
    --jsonl bench_results/measure_mvp_baseline_156.jsonl \
    --table-out bench_results/measure_mvp_baseline_156.md
python3 scripts/measure_report.py check-schema \
    bench_results/measure_mvp_baseline_156.jsonl

# #132 conic sweep 再基準化
python3 scripts/run_conic_sweep.py \
    --suite-root data/conic_bench --run-root bench_results/conic_sweep_run_156 \
    --jsonl bench_results/conic_sweep_156.jsonl \
    --csv bench_results/conic_sweep_156.csv \
    --table-out bench_results/conic_sweep_156.md

# conic 新旧ハーネス A/B (上と同 suite・同 binary。旧スクリプトは
# 85dd0e06 から復元して --skip-generate で実行)
git show 85dd0e06:scripts/run_conic_sweep.py > /tmp/old_scripts/run_conic_sweep.py
git show 85dd0e06:scripts/conic_harness.py > /tmp/old_scripts/conic_harness.py
git show 85dd0e06:scripts/measure_solve.py > /tmp/old_scripts/measure_solve.py
git show 85dd0e06:scripts/gen_conic_bench.py > /tmp/old_scripts/gen_conic_bench.py
git show 85dd0e06:scripts/cbflib.py > /tmp/old_scripts/cbflib.py
cd /tmp/old_scripts && python3 run_conic_sweep.py --suite-root <repo>/data/conic_bench \
    --skip-generate --binary <repo-main>/target/release/examples/solve_cbf ...
```
