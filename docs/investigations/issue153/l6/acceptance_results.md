# issue #153 受け入れサブセット結果表 (L6, 本番コミット 9873d9ec)

provenance (規律 D に基づく必須ヘッダ):

* commit: `9873d9ecc893fe123a42a5dab9e0b6f190f81e0e` (branch feat/conic-border-production-153)
* binary: `target/release/examples/solve_cbf`
  SHA-256 `41b833bb44d34ba0679edc0217f1af91a8d51bd716141303d8ed26b8c00a8b4d`
* 実行: 上コミットの working tree から `cargo build --release --example solve_cbf` 後、
  `solve_cbf --eps <eps> --dump <dir> <cbf>` を直列実行 (2026-12-07 JST)
* 検証: verify_generic.py (origin/diag/qcqp-153-bench docs l45/e/scripts 同一ファイル、
  cbflib.py は本 branch scripts/ の同一物) — **gate_mode=full**
  (dump 全レイアウト修正 (C) により双対側まで元座標で独立検証。E 期の primal-only 脱法不要)
* oracle: cvxpy + CLARABEL (独立ソルバ)、GATE_ORACLE=1e-4 / eps tier 1e-5
* 証跡: `/home/whisky/develop/evidence/issue153/l6/accept_runs_9873d9e/` (stdout.csv,
  dump.txt.unscaled, dump-map.json, runs.jsonl, verify.jsonl)

| run | status | eps | obj | iters | internal s | wall s | RSS MiB | rp_inf | rd_inf | s·z | sz_ident | oracle_rel | verified(strict) | verified(eps tier) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b1000_s2_1e-6 | Optimal | 1e-06 | -1.0811958677e+00 | 17 | 0.004 | 0.006 | 11.6 | 3.2e-10 | 2.4e-10 | 1.5e-06 | -1.1e-09 | 2.3e-07 | ✅ | ✅ |
| b1000_s2_1e-10 | Optimal | 1e-10 | -1.0811963401e+00 | 21 | 0.004 | 0.007 | 11.6 | 2.5e-15 | 8.6e-16 | 2.6e-11 | 1.5e-15 | 1.9e-10 | ✅ | ✅ |
| b1000_s3_1e-6 | Optimal | 1e-06 | -1.0658850479e+00 | 16 | 0.003 | 0.006 | 11.6 | 3.5e-11 | 2.6e-11 | 1.2e-06 | -1.2e-10 | 1.5e-07 | ✅ | ✅ |
| b10000_s2_1e-6 | Optimal | 1e-06 | -4.9221341651e+00 | 14 | 0.050 | 0.059 | 11.6 | 3.3e-11 | 2.1e-11 | 4.5e-06 | -5.3e-10 | 2.2e-07 | ✅ | ✅ |
| b10000_s3_1e-6 | Optimal | 1e-06 | -4.8062729922e+00 | 14 | 0.047 | 0.056 | 11.6 | 7.9e-13 | 5.2e-13 | 3.1e-07 | -1.3e-11 | 1.5e-08 | ✅ | ✅ |
| b30000_s2_1e-6 | Optimal | 1e-06 | -1.5850894282e+01 | 14 | 0.312 | 0.334 | 14.8 | 2.9e-15 | 3.1e-14 | 1.1e-05 | 1.9e-14 | 1.7e-07 | ✅ | ✅ |
| b30000_s3_1e-6 | Optimal | 1e-06 | -1.5671140899e+01 | 15 | 0.354 | 0.376 | 15.3 | 3.6e-12 | 2.4e-12 | 1.5e-06 | -1.9e-10 | 2.2e-08 | ✅ | ✅ |
| b50000_s2_1e-6 | Optimal | 1e-06 | -2.4788316929e+01 | 15 | 0.811 | 0.845 | 25.4 | 3.4e-15 | 2.0e-14 | 5.8e-06 | 4.4e-14 | 6.3e-08 | ✅ | ✅ |
| b70000_s2_1e-6 | Optimal | 1e-06 | -3.4910581196e+01 | 15 | 1.398 | 1.444 | 34.3 | 3.5e-15 | 1.1e-14 | 6.1e-06 | 5.9e-14 | 4.7e-08 | ✅ | ✅ |
| b85000_s2_1e-6 | Optimal | 1e-06 | -4.3766428655e+01 | 16 | 2.087 | 2.145 | 43.3 | 1.5e-11 | 9.8e-12 | 2.9e-05 | -2.2e-09 | 1.7e-07 | ✅ | ✅ |
| s3_b100000_s3_1e-6 | Optimal | 1e-06 | -5.0665422967e+01 | 16 | 2.799 | 2.869 | 50.7 | 2.2e-11 | 1.4e-11 | 1.3e-05 | -3.7e-09 | 6.4e-08 | ✅ | ✅ |
| s2_b100000_s2_1e-6 | Optimal | 1e-06 | -5.1259954390e+01 | 15 | 2.660 | 2.727 | 52.1 | 4.0e-15 | 1.7e-14 | 1.1e-05 | 9.7e-14 | 5.5e-08 | ✅ | ✅ |

要約: **12/12 Optimal / strict full-KKT 検証 12 / eps-tier 検証 12 / oracle 一致
(最大 oracle_rel = 2.3e-7)**。b70000 (元 #153 再現問題) は 15 iters・wall 1.44 s・
rp=3.5e-15 / rd=1.1e-14。元 issue の失敗モード (収束不能/誤 step) は本番経路で消滅。

nnzL / factorize 列について: 本番ビルドには diag 専用計装 (OTSPOT_Q153_* env) は
存在しない (第 3 段階で撤廃済み)。実測値としての構造列は RSS と internal 時間で
担保し、LDL nnz 内訳の計装は diag branch (`origin/diag/qcqp-153-bench`) の
l45 証跡が担う (provenance 混在回避のため本表には混記しない)。

sentinel red/green 記録 (本 commit まで、各 § は revert 時 fail を実測):
* §4-1 root_stable: 相対閾値版で誤線形化 → `w=(1,0), dw=(0,1e-8)` 反例が赤
* §4-2 NT scaling: revert で `'W z non-finite at 1'` panic 赤 / 緑化確認
* §4-3 Dot2: 素 dot で破れミラー対 `dot=-3.56` (真値 1) 赤 → 補償版緑
* §4-4 動的範囲: 2^1200/2^1600 系 sentinel 赤/緑
* §4-5 ordering 契約 / §4-6 pivot 整合: `conic_external_ldl_matches_internal_order` 緑
* §C dump: Soc オフセット欠落バグ実測 rp=7.36 で赤 → finalize 修正で緑 (実バグ実検出)

