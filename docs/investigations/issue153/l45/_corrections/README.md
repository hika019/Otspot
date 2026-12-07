# _corrections — issue #153 §1 数学記述訂正断片 (README 差替用)

各ファイルは (種別: 誤り/不精确/補足) + 原文引用 + 訂正後命題 + README 推奨表現 +
再計算コード参照 を含む。再計算はすべて
`~/.hermes/cache/scratch/m153fix/scripts/` の独自実装による (既存報告の引用に
依存する箇所は引用元を明示)。

| ファイル | 対象 | 種別 |
|---|---|---|
| xi_bound.md | a2b A5「反転は \|ξ\|≤1 帯のみ」 | 不精确 (d≥3 で定理として誤り、反例構成済) |
| rayleigh_reconcile.md | progress「400 ブロック中 30 で負」 | 現象実在/件数再現不能 (**残存矛盾明示**)/a1 反論は正当 |
| extended_kkt.md | c1 C2「aux ±1 ゆえ特異化しない」 | 不精确 (対角ブロックの話を読者が見る形で再定式化) |
| verification_breakdown.md | d README「検証 67/67」 | 不精确 (portfolio 20 run が primal-only) |
| f1_scope.md | d README「E11≡E01 全セル同一」 | 誤り (25/25 ペアで数値相違。救援レベルのみ一致) |

総括報告: `~/.hermes/cache/scratch/m153fix/report.md`。
