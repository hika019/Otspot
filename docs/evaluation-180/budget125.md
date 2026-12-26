# 親の停止判定と LP の復元を含む統合比較（#125・#227）

[問題別の記録](budget125.csv) で `a7bcf93b` と統合候補 `53706ace` を比較した。
両版で通常の 34 問が全て Optimal、目的値照合は **34/34**。
別実行の元問題の証明書検査は調整用 16/16、外部 3/3 が合格した。
19 問全てで解ファイルの SHA-256 が一致し、相対ギャップの最大値は 9.612e−7 未満だった。

| 系統 | 問題数 | 内部求解 ms（基準 → 候補） | プロセス経過 ms（基準 → 候補） | 両版の反復数 |
|---|---:|---:|---:|---|
| LP | 6 | 219.456 → 216.564 | 353 → 331 | 未取得 |
| MILP | 6 | 95.743 → 89.380 | 223 → 212 | 81 ノード、緩和 5,116 |
| QP | 6 | 30.435 → 32.171 | 177 → 186 | 91、因子化 91 |
| SOCP | 8 | 73 → 72 | 231 → 239 | 96 |
| 凸 QCQP | 8 | 104 → 101 | 258 → 264 | 120 |
| 通常実行の合計 | 34 | 522.634 → 511.115 | 1,242 → 1,232 | — |
| 証明書検査の再実行 | 16 | 175 → 177 | 542 → 548 | 216 |
| 外部 chainsing-1000-2 | 1 | 126 → 127 | 174 → 173 | 19 |
| 外部 nql180 | 1 | 10,409 → 10,124 | 11,119 → 10,847 | 21 |
| 外部 qssp90 | 1 | 3,746 → 3,773 | 4,068 → 4,100 | 24 |

通常 34 問の最大 RSS は 24,502,272 → 24,494,080 B、外部 3 問は 352,813,056 → 352,821,248 B。
LP・MILP・QP 18 問の累積割当は 272,636,138 → 272,636,120 B。
全 106 回の実行で時間切れと OOM kill は 0 件。
各問の判定・記録された目的値・取得できた反復数に差はなかった。
複数の変更を含む単回測定のため、所要時間の差から個別の修正効果は判断できない。

## 比較範囲と再現手順

[前回の比較](followup.md) と同じ [38 問](../evaluation-178/inputs.csv) を SHA-256 で照合した。
34 問の目的値照合は LP・MILP・QP で相対 1e−5、円錐で相対 1e−4 または絶対 1e−7 とする。
このうち SOCP と凸 QCQP の計 16 問は、別の実行で元の座標における証明書も検査した。
外部集合の連続 3 問は独立の参照目的値がないため、証明書検査に通っても分類は `NO_ORACLE` とする。
`10_0_4_w` は整数変数を含み、連続問題用の検証器では判定できない。未実行の両行を `UNSUPPORTED` として残した。

1 ジョブ・1 スレッド、許容差 1e−6、上限 12 GiB。LP・MILP・QP の内部期限は 1,000 秒、
プロセスの期限は 1,300 秒。円錐のプロセス期限は 1,000 秒。各段階は各版 1 回。
LP の反復数と円錐の累積割当量は計測器の出力に含まれない。
同一の外部集合を再利用し、特に `nql180` は既に調査にも用いた。
未知の大規模入力への一般化や、MIQP・非凸 QCQP・親取消時の所要時間はこの比較の範囲外とする。

[入力とバイナリの準備](prepare.sh) では基準版を今回のものに差し替え、タグのビルドを省く。
実測では入力を再生成せず、前回の保存分を照合して使用した。
[ハーネス](cumulative.sh) と [全件表の生成](records.py) では比較対象からタグだけを外す。

```bash
set -euo pipefail
here="$PWD/docs/evaluation-180"
repo=$PWD
root=$(mktemp -d /tmp/opencode/ab125.XXXXXXXX)
export CARGO_BUILD_JOBS=2 OPENBLAS_CORETYPE=NEHALEM PYTHONPATH="$here"
cd "$root"
sed -e "s|^repo=.*|repo=$repo|" -e 's/^build baseline .*/build baseline a7bcf93b35d9c095f5ce8e872413b5c444b352c9/' \
    -e '/^build tag /d' "$here/prepare.sh" > prepare125.sh
bash prepare125.sh 53706ace073e002b684ca2ca3958ee61f1a23105
sed -e "s|^here=.*|here=$here|" -e 's/^for v in baseline current tag; do$/for v in baseline current; do/' \
    -e 's|^python3 "$here/records.py"|python3 ./records125.py|' "$here/cumulative.sh" > ab.sh
sed -e 's/("baseline", "current", "tag")/("baseline", "current")/' "$here/records.py" > records125.py
bash ab.sh
cat runs/exit.txt
```

## 実行版とバイナリ

計測側の commit は `7881e55de459c305ce786aa684a1c1c66e547131`。
求解側は `baseline` が `a7bcf93b35d9c095f5ce8e872413b5c444b352c9`、
`current` が `53706ace073e002b684ca2ca3958ee61f1a23105`。
実行開始は Sat Dec 26 16:44:47 UTC 2026。
各バイナリの SHA-256 は以下の通り。

```text
b6784eac1b5eccec640e6bdcc61b0ff5ae060ea425ae15fb328a7dee95326582  bin/baseline/milp_solve
66f2daa01b032920e45299c15e57507f922ae51ab32da208efd6c648e3eb53aa  bin/current/milp_solve
c95d72a3e7f7cd6bc9a115f8d06857f63314a191c926d7f8a30fe095ce3a5356  bin/baseline/qps_benchmark
1d56a2b60e4ef48870dbf1b3abd4159f3511c5eafc3377144f3d4b49afde3ff7  bin/current/qps_benchmark
5769b6889e94c4f666dbe6de53785591b790de9144e0e377cce8a08907d36aec  bin/baseline/solve_cbf
66fd49693b79919ff66018b97220309e559eefea2f9bacfe40493d966474eb2c  bin/current/solve_cbf
```
