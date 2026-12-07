# verify_tools — 訂正報告の再計算スクリプト一式 (issue #153 §5 永続化)

診断期 (~/.hermes/cache/scratch) に散在していた再計算スクリプトの
**証跡コピー** (元: `~/.hermes/cache/scratch/m153fix/scripts/*` と
`~/.hermes/cache/scratch/rev153l45/` のレビュー側スクリプト)。
入力はすべて `/home/whisky/develop/evidence/issue153/l45/` の永続証跡を
指しており、scratch 側の生成物が消えても再実行できる。
実行環境: `/usr/bin/python3` (numpy / mpmath / sympy / scipy 使用)。

## スクリプトと対応する訂正

| スクリプト | 内容 (対応訂正) | 実行方法 |
|---|---|---|
| `recon_nt.py` | a1 `blocks.jsonl` 保存ビットの NT 連鎖再計算 400/400 ビット一致検証 (`_corrections/rayleigh_reconcile.md` 照合設定) | `python3 recon_nt.py` (a1 rawlogs の展開先を先頭定数で指定) |
| `exact_inertia.py` | 分数 Bareiss + Sturm 符号列による**正確な慣性計算**オラクル (D2/D3/D4 定義) | ライブラリ (psd_reconcile2 が import) |
| `psd_reconcile2.py` | b50000 全 6000 ブロック × 7 定義の「負 Rayleigh」件数再集計 (30/400 再現不能の根拠表) | `python3 psd_reconcile2.py` → `psd_reconcile2_out.txt` |
| `psd_reconcile.py` `exact_psd.py` `dbg_psd.py` `dbg2.py` `test_psd.py` `test_psd_arrow.py` | 上記の初版・デバッグ・自己検証 (f64 eigvalsh が判定オラクルにならないことの対照含む) | 順次 `python3 <file>` |
| `neg_quantify.py` | 負ブロックの規模定量化 (厳密 Rayleigh 証人 |rq| vs Weyl 限界) — `_corrections/rayleigh_reconcile.md` §2 の数値 | `python3 neg_quantify.py` → `neg_quant.txt` |
| `xi_bound.py` `xi_bound2.py` | ξ 保証帯の反例構成 (`_corrections/xi_bound.md`: d≥3 で「|ξ|≤1 帯のみ」は誤り) | `python3 xi_bound2.py` |
| `verify_breakdown.py` | d README「検証 67/67」の内訳分離 (portfolio 20 run primal-only) — `_corrections/verification_breakdown.md` | `python3 verify_breakdown.py` |
| `time_one.py` `time_paths.py` | 経路別 timing 再測 (F1/F2 効果分離の補助) | 要 solve_cbf バイナリ (`OTSPOT_Q153_*` 診断 env 対応ビルド — 復元済 `2d4fec3e` ビルドで可、provenance.md §2-4) |
| `check_claim1.py` | progress README Claim-1 (a1 chain/exact CSV) の独立再集計 (rev153l45 レビュー側) | `python3 check_claim1.py` |
| `weyl_threshold_check.py` | **本班追加**: Weyl 閾値 1/u (c(d)≤√d) 再導出の数値検証 — `_corrections/rayleigh_reconcile.md` §2.1 (1/√u 誤りの訂正根拠) | `python3 weyl_threshold_check.py` |

注意:
- 一部スクリプトは診断 env 付きバイナリ (`OTSPOT_Q153_*`) や a1
  `rawlogs.tar.gz` の展開を前提とする。前提パスは各スクリプト先頭の
  絶対パス定数に明記 (evidence 永続パス)。
- `rev153l45/raw/` (展開生データ) と `review-report.md` (レビュー本文) は
  量大・性質が不同的のため未同梱 — 必要なら scratch 所在 (2026-12-06 時点)
  もしくは evidence 側一次物から再取得する。
- 再実行結果が上表の訂正断片 (`l45/_corrections/`) と食い違った場合は
  訂正断屏の側を差し替えること (証跡は計算の写しであり逆ではない)。
