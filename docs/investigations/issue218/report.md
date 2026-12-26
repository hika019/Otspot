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

## 追調査と修正（`9a0cef56`、適用範囲の限定 `996d9395`）

### LDL 分解の破綻

`ae96caef` で最初の縮約問題を追跡した。反復 48 で最初の LDL 分解失敗が発生し、
この試行の正則化再試行 735 回すべてが faer の `ZeroPivot`（報告 index 5018）に対応した。
最初の失敗時点で因子の格納領域に無限大が 3707 個あった。
分解後の健全性プローブで拒否された回数は 0。反復 128 では PMM の係数が 1e-14 でも
分解が通るまでに 6 回増やされ、実際に解いた系は ρ=δ≈1e-8 だった。

対角の符号を指定する LDL では、大きくても想定と逆符号のピボットは
小さな固定値（絶対値 1e-8）に置き換わる。これを分母とする後続の消去で桁溢れし得る。
3 行の反例 `K = [[1,a,0],[a,1,a],[0,a,-1]]`、`a = 2^504` では、
第 2 ピボットは `1−a²`。これを +1e-8 にすると、第 3 ピボット `−1−a²/1e-8` が
binary64 の表現範囲を超える。計算した符号を使えば、元の第 1 列を右辺として解が
`[1,0,0]` になる。この例は破綻の仕組みを小規模に検査するためのもの。

### 再試行の範囲

最終版では [QP の IP-PMM](../../../otspot-core/src/qp/ipm_core/ippmm/factorize.rs) が
拡大 KKT を f64 で事前置換して直接分解するときだけ、
`PivotPolicy::RetryWithPivotSigns` を指定する。Schur 系や汎用 KKT API の既定動作は
入力対角の符号を指定した分解に失敗した時点で呼び出し元に制御を返す。

[修正箇所](../../../otspot-num/src/linalg/ldl.rs) では、
[KKT 因子の生成](../../../otspot-num/src/linalg/kkt_solver/reserved_solve.rs) から依頼された
f64 数値分解が `SingularOrIndefinite` を返した場合だけ、計算したピボット自身の符号で
同じ行列を 1 回再分解する。微小ピボットへの閾値と補正量、行列の正則化係数、
置換と記号分解は維持する。低水準 LDL の直接生成、倍々精度経路の事前分解、
PSD 判定には適用しない。#207 の固定変数の消去条件も変えていない。

再試行は同じメモリ予約内で行い、各分解の前後に期限と取消を確認する。
メモリ不足や停止要求を再試行の理由にしない。再分解も失敗すれば従来のエラー処理へ戻す。
`KktFactor::solve*` は元行列で残差を検査し、QP の最適性判定は元の許容値を使う。
同じ係数での再分解は因子化時間に含まれ、係数を増やした回数 `ipm_reg_retries` には加算されない。

### 円錐問題との切り分け

初版 `9a0cef56`（統合先 `57bfee2d`）は検算付き KKT の f64 分解に広く適用した。
#128 の nql180 では `ae96caef` の 21 反復に対し、初版を含む `c0e3c813` は 146 反復だった。
[円錐ソルバー](../../../otspot-core/src/conic/kkt.rs) は分解失敗を受けて正則化係数を増やし、
Jacobi 平衡化も試す。直前に成功した方法を次の反復で優先するため、内部で先に再分解すると
次の探索方向やその後の試行順が変わり得る。`996d9395`（統合先 `2048ccf4`）では
通常分解と平衡化後の分解をともに既定動作に戻した。
[外部問題の検証](../../evaluation-180/holdout.py) を `2048ccf4` で再実行したところ、
nql180 は Optimal、21 反復、10.889 秒。`dump.txt.unscaled` と `dump-map.json` は
`ae96caef` とバイト単位で一致した。

3 行の反例で、既定 API は分解エラーを返してメモリ予約を解放し、明示指定時のみ
元の方程式を満たす解が得られることを検査する。

### 再現と検算

`ae96caef` と `9a0cef56` の各 worktree で上記のデータ検査後、次のベンチを順次実行する。
修正後の計測はコミット前に行ったため、ハーネスの記録は `ae96caef` 上の `fix/fix218`。
両測定時に他のビルドが並走していたため、時間から速度の差は評価しない。
分解失敗を追う場合は単独実行用の作業ツリーで、`run_numeric_factorization` が
`ZeroPivot` を変換する前に index と `l_values` 中の無限大の個数を記録する。
`factorize_kkt_with_retry` では各回の `rho_retry`、`delta_retry`、
分解結果と健全性プローブの成否を上記の反復履歴と突き合わせる。

```bash
mkdir -p /tmp/opencode
out=$(mktemp -d /tmp/opencode/qp218.XXXXXXXX)
BENCH_KEEP_LOGS=1 bash scripts/bench_parallel.sh --data-dir data/maros_meszaros \
    --eps 1e-6 --timeout 1000 --jobs 6 --output "$out/maros.txt"
```

| QPILOTNO | 判定 | 秒 | iters | ipm_reg_retries | pfn |
|---|---|---:|---:|---:|---:|
| `ae96caef` | STALLED | 32.506 | 176 | 735 | 1.5e-3 |
| `9a0cef56` | PASS | 4.069 | 119 | 0 | 6.1e-10 |

全 138 問では PASS 133 → 134、STALLED 5 → 4、TIMEOUT は両版 0。
QPILOTNO 以外の 137 問では判定、iters、正則化再試行数、表示精度での pfn と目的値が一致した。
両版で STALLED のままなのは AUG2DCQP、QPCBOEI2、STADAT1、VALUES。

原座標の検算には、単独実行時に保存した x と [check.py](check.py) を使える。
修正後の解で最大正規化行違反は 6.09489e-10（RMMC02）、RMMC01 は 6.09479e-10、
最大上下限違反は 0。ハーネスの相対双対残差 dfr は 1.4e-13 だった。

範囲を限定した `996d9395` で上記の単独実行を再度行った。QPILOTNO は
PASS、1.972 秒、119 反復、正則化再試行 0、dfr 1.4e-13。
別途保存した解の最大正規化行違反は 6.09489e-10（RMMC02）、最大上下限違反は 0。
単独実行にも別ビルドが並走したため、全問実行との時間比較には用いない。

修正後の 2 つの回帰テストは次のコマンドで再現できる。修正を外すと
3 行の反例で分解エラー、QPILOTNO で STALLED となる。

```bash
cargo nextest run --release --features parallel \
    -E 'test(kkt_pivot_sign_retry) | test(qpilotno_retained_fixed_columns)'
```
