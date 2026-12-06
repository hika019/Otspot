# Issue #153 L6 — Provenance マニフェスト仕様と診断期 SHA 監査

実装: `scripts/provenance.py` (`record` / `audit`)。診断期の教訓
(バイナリ SHA 主張の食い違い・実体消失) を構造的に防ぐため、
**L6 の新規実行は必ず本マニフェスト経由**とする (運用規則)。

## 1. レコード仕様 (JSONL、1 run = 1 行)

```jsonc
{
  "ts": "ISO8601", "host": "uname",
  "run_id": "…",                         // ランナーの run ディレクトリ名
  "binary":  { "path": …, "sha256": …,  // 実行バイナリの実測 SHA
               "commit": …,             // ビルド元コミット (git rev-parse HEAD)
               "build_cmd": …, "toolchain": "rustc -V" },
  "input":   { "path": …, "sha256": … }, // 入力 CBF の実測 SHA (run 時)
  "eps": …,                              // ランナー登録値 (run 名の文字列推測禁止)
  "env_flags": { "OTSPOT_…": … } ,       // run ディレクトリの env.json sidecar
  "result":  { "status", "objective", "iterations",
               "stdout_csv_sha", "dump_sha" },
  "verifier": { "verifier": "acceptance_verify.py",
                "verifier_sha": …,       // 検証器スクリプト自体の SHA
                "verdict": "full_kkt|primal_only|oracle_missing|fail",
                "fail_reasons": [...] }
}
```

束の方向: `binary.sha256 ↔ commit ↔ (input.sha256, eps, env) ↔ result ↔
verdict(verifier_sha)`。検証 JSONL のレコードとは `run_id` と
`verdict.verdict` で突合する (`provenance.py record --verdicts
accept_*.jsonl` が自動で束ねる)。

運用規則 (L6 班への引き継ぎ):
1. 実行前に `cargo build` 済みバイナリの `sha256sum` と `git rev-parse
   HEAD` を記録し、実行後に `provenance.py record` を走らせる。
2. マニフェストなしの run は受入検証の対象外 (検証器が走る前に
   provenance を要求する)。
3. `binary.build_cmd` / `toolchain` を埋める (今回の復元成功が示すとおり
   同一 tree + toolchain 固定なら再構築が同一バイト列を返すため、実体
   消失後も SHA 主張を再検証できる)。
4. 診断 env を使った run は `env.json` sidecar を run ディレクトリに置く
   (旧 run は復元不能なので null 申告)。

## 2. 診断期 D/E SHA 監査結果 (2026-12-07、`tables/provenance_audit.json`)

| # | 項目 | 事実 | 結論 |
|---|---|---|---|
| 1 | d/README 主張 `9a94ad73…` vs `d/binary.sha256` ファイル `efd42266…` | 不一致 | ファイル側が孤児。どのコミット・何時のビルドかも記録なし |
| 2 | e/README (fresh build @HEAD `2d4fec3e` = `9a94ad73…` に一致と自己申告) | 自己申告のみ | 実体は m153 target の上書きで消失 → 再構築で検証 (4) |
| 3 | git 系譜: D 期最終 src コミット `bdbe127e` → e HEAD `2d4fec3e` → WP-E `c6c4a56c` の solver 側 diff | **空** (docs/証跡差分のみ) | D 期後期と E 期は同一ソースからのビルドでよい = 両 README の同一 SHA 主張と整合 |
| 4 | 再構築再現: 共有 clone 経由で `2d4fec3e` を fresh build (toolchain 1.95.0 固定、異パス) | **`9a94ad73…` がバイト一致で再現** (詳細 `tables/rebuild_attempt.txt`) | D README・E README の主張は**独立再検証により成立**。診断期バイナリは復元可能 (`~/.hermes/cache/scratch/diag-rebuild/repo/target/release/examples/solve_cbf`) |
| 5 | `efd42266…` の系譜 | 既知コミット/ビルド状態に対応付けられず (実体消失・記録なし) | **不明は不明として申告** — 旧ビルド snapshot と推定されるが一次証拠なし。task 記述「d/binary.sha256=9a94ad73」も実物と不一致 (実物は efd42266) |
| 6 | 現存 solve_cbf 実体 | m153 `7a50791a…` (本番班進行中)、q153-accept `9e67eb37…` (= cc06089a ツリーのビルド) | いずれも診断期 SHA とは無関係 — 混用禁止 (マニフェストの commit 欄で区別) |

副次発見 (正直申告): e/README 申告の HEAD `2d4fec3e` は
origin/diag/qcqp-153-bench の現 tip 系譜には存在しない (同じ subject の
`df549e56` に相当 — m153 ローカルで amend/rebase された可能性)。ただし
solver 側ソースは tip 系譜と同一であることを §3 の diff で確認済みなので、
バイナリ結論への影響はない。

## 3. 再現コマンド

```
python3 scripts/provenance.py audit --out tables/provenance_audit.json
python3 scripts/provenance.py record --runs DIR --map MAP.json \
    --binary target/release/examples/solve_cbf --commit $(git rev-parse HEAD) \
    --build-cmd "cargo build --release --example solve_cbf" \
    --verifier scripts/acceptance_verify.py --verdicts accept_x.jsonl \
    --out tables/manifest_x.jsonl
```
