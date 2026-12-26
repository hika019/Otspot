# #218 QPILOTNO が STALLED に変わる条件

**#207 の `eedaa1f3` とその親 `219a230b` の間で PASS → STALLED を再現した。**
固定変数を消す際に右辺を厳密に更新できるか検査するようになり、縮約後の問題が変わった。
調査時の origin/main（`21ef1635`、#212 マージ後）でも同じ結果になる。
原問題での主実行可能性違反が許容値を超えているため、STALLED を PASS に読み替える根拠はない。

## 退行境界

Maros–Mészáros の QPILOTNO 1 問。eps=1e-6、timeout=1000 秒、jobs=6。
v0.7.7 と #211 は過去のサンプル測定
`bench_results/perf-137923c3/{results,phases}.csv` の QPILOTNO 行を転記。
ほかは各版を無改変で単独再測定した（1 問のため実働 1 ワーカー）。
経過時間は参考値。iters と reg はハーネスの報告値で、全試行の合計ではない。

| 版 | 判定 | 秒（実行順） | iters | ipm_reg_retries | pfn |
|---|---|---|---:|---:|---:|
| v0.7.7 `897e0567` | PASS ×3 | 1.490 / 1.512 / 1.561 | 105 | 49 | 1.7e-10 |
| `219a230b` | PASS | 1.496 | 105 | 49 | 1.7e-10 |
| `eedaa1f3` | STALLED | 15.280 | 176 | 735 | 1.5e-3 |
| #211 `137923c3` | STALLED ×3 | 13.103 / 12.699 / 12.755 | 176 | 735 | 1.5e-3 |
| #212 `21ef1635` | STALLED | 13.552 | 176 | 735 | 1.5e-3 |

入力は 2172 変数、975 行、A の非零 13057、Q の非零 876、固定 204 列。
両コミットで QPS を独立に読み直し、G 行の符号と Q の対称性を合わせて
A、Q、目的係数、行の向き、右辺、上下限をパーサ出力と照合した。差分は 0 件。
既定設定の `run_qp_presolve_phase1` と `run_qp_presolve_phase2` の各出力は次の通り。

| 版 | 変数 | 行 | A 非零 | Q 非零 | 固定列 |
|---|---:|---:|---:|---:|---:|
| `219a230b`（両段階） | 1932 | 916 | 12097 | 593 | 1 |
| `eedaa1f3`, `21ef1635`（両段階） | 1947 | 922 | 12158 | 697 | 11 |

従来は大幅な右辺変更を避けるため GOVT01 のみ残った。
新たに PLWU01、PODR01、PGDR01、E1COL02〜08 も残る。
元の非ゼロ固定 11 列すべてに、積または右辺の差を binary64 で正確に表現できない行がある。

## 原問題での検算と対照実験

`21ef1635` に測定用の出力を追加し、各条件で 1 回実行した。
最後の列は [check.py](check.py) が元の QPS と出力 x だけから
binary64 の値を有理数として計算した最大行違反。各行の違反量を
`1 + |Ax| + |b|` で割る。浮動小数点で集計した pfn とは丸め誤差の影響が異なる。
上下限の絶対違反は等式化の 3.90e-13 以外すべて 0。

| 条件 | 判定 | 秒 | iters | reg | 最大行違反 |
|---|---|---:|---:|---:|---|
| 既定 | STALLED | 13.599 | 176 | 735 | 1.54220e-3 RMMC01 |
| 非ゼロ固定 11 列を等式化 | STALLED | 12.326 | 175 | 723 | 1.83892e-4 RMMC01 |
| KDRL01 行だけ 5 倍 | STALLED | 18.758 | 179 | 732 | 1.03885e-5 RMMC01 |
| 診断用に Step 1 の検査を旧条件に戻す | PASS | 1.389 | 104 | 30 | 6.54431e-11 POPL08 |
| 同じ操作を PODR01 と PGDR01 に限定 | PASS | 1.803 | 106 | 47 | 5.82858e-11 POPL03 |
| 同じ操作を上記 2 列以外に限定 | STALLED | 15.053 | 181 | 726 | 4.47881e-5 RMMC01 |

2 列の消去を許すだけでこの入力の判定は変わる。一方、2 列は KDRL01 等式
`−0.2 PODR01 − 0.2 PGDR01 − UDRL01 = −147` に現れる。
固定値 420 と 315 を代入すると、十進数としては UDRL01=0。
読み込み後の binary64 の値を厳密に使うと UDRL01=−147/2^54 ≈ −8.16e−15 となり、既定下限 0 と矛盾する。
旧条件の消去はこの差を丸めで消し得る。PASS は許容誤差内の判定であり、
参照値も `maros_meszaros.csv` で未認証のため、#207 の検査は維持する。

5 倍は十進入力上で同値な整数係数の式に置き換え、この矛盾だけを解消する対照。
読み込み後の係数と行スケールも変わる。等式化は固定境界を自由変数と単独等式に移し、
縮約後の固定列が 0 になる。それぞれ単独では収束しないため、微小な矛盾や固定上下限の表現だけでは説明しきれない。

## IPM の追跡

既定の最初の縮約問題に対する 3 試行は内部 eps が順に 3.08e-13、3.08e-14、3.08e-12。
反復 0〜176 で主・双対残差ノルム、μ、相対 gap、累積正則化再試行数は 3 回とも一致した。
反復 176 では `nr_p_rel=1.38249e-8`、`nr_d_rel=3.25761e-11`、
`μ=6.34e-300`、`gap.rel=−4.19905e-9`。μ が小さくても残差と gap の収束条件は満たさない。
後続の原寸問題 2 試行も成功しなかった。1000 秒の制限には到達していない。

今回絞り込んだのは縮約の変更と収束失敗の関係まで。
次の調査対象は RMMC01 の残差が残る数値的要因と、内部 eps のみを変えた再試行で同じ履歴を辿る条件。
他の入力で再試行が有効な場合があるため、この結果から一律の省略は判断できない。

## 再現

データ取得済みの調査専用 worktree で、各対象コミットに切り替えてから次を実行する。
出力先は毎回新規作成する。異なる版を並行実行しない。

```bash
set -eu
export CARGO_BUILD_JOBS=3 BENCH_KEEP_LOGS=1
df -h /
bash scripts/download_all_bench_data.sh --check maros_meszaros
mkdir -p /tmp/opencode
out=$(mktemp -d /tmp/opencode/qp218.XXXXXXXX)
mkdir "$out/maros_meszaros"
cp "$PWD/data/maros_meszaros/QPILOTNO.QPS" "$out/maros_meszaros/"
export QP_X="$out/solution.x"
bash scripts/bench_parallel.sh --data-dir "$out/maros_meszaros" \
    --eps 1e-6 --timeout 1000 --jobs 6 --output "$out/result.txt"
```

検算する場合は事前に、この報告を含む版から `check.py` を作業ツリー外へ保存する。
測定用に `otspot-dev/src/bin/qps_benchmark.rs` の
`let result = solve_qp_with(&prob, &solve_opts);` 直後に次の 1 行を一時追加し、
上記手順の後に `python3 /path/to/check.py "$QP_X"` をリポジトリ直下で実行する。
引数を省くと固定列と KDRL01 の計算だけを確認できる。

```rust
std::fs::write(std::env::var("QP_X").unwrap(), format!("{:?}", result.solution)).unwrap();
```

- 等式化では入力の**コピー**で非ゼロの `FX` 11 件を `FR` に変更し、各列に 1 行ずつ
  `x_j = 固定値` を元の FX 順で ROWS と RHS の末尾に追加する。COLUMNS の各対象列の先頭に係数 1 を加える。
  5 倍の実験は別のコピーで KDRL01 の係数と右辺を `−1, −1, −5, −735` にする。
  上記の cp 実行後、ハーネス起動前に編集する。
- 診断用の旧条件は `presolve/qp_transforms/steps_basic.rs` の `step1_fix_var` に限り
  `can_shift_column` の拒否を対象列でのみ外す。大きな右辺変化の検査は維持する。
  PODR01、PGDR01 の 0 始まり列番号は 30、44。診断は使い捨ての作業ツリーだけで行う。
- 反復履歴は `qp/ipm_core/ippmm/iter.rs` の `measures.converged(eps)` 判定の直前で
  `iter, eps, nr_p, nr_d, nr_p_rel, nr_d_rel, mu, gap.rel, total_reg_retries` を
  標準エラーへ出し、ハーネスが保存した `group_001.log` を試行ごとに比較する。
