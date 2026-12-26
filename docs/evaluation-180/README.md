# 円錐の規模別検証と累積比較（#180）

[計画 #128](https://github.com/hika019/Otspot/issues/128) のうち、#202 と #203 の求解コードを含む `eedaa1f3` を評価した。計測スクリプトは #201 を含む `e2aac98a`。
[固定集合の比較](cumulative.md) は [#178](../evaluation-178/README.md) の34問と外部4問を使用。
[規模別の全件表](stress.csv) は生成32問と、そのうち16問の変換96件を別々に数える。固定集合の円錐16問と生成32問の先頭16問は同じ入力なので通算しない。

## 統合候補での追試（#128）

[固定集合の再測定](followup.md) は QP 証明書・KKT 分解の修正を含む `2048ccf4` が対象。
初回評価と同じ入力を使い、基準版と v0.7.7 も同じ環境で測り直した。

## 初回評価後の再検証（#205・#206）

修正版 `419aabe050` を初回と同じ入力で再検証した。release parallel、1ジョブ、許容差 1e−6、上限1,000秒・12 GiB。外部の連続3問はすべて元座標の証明書に合格した。既知目的値はなく、分類は `NO_ORACLE`。MISOCP 1問は引き続き対象外。

- `nql180` の第2反復では、予測方向の線形系の相対残差は 1.40e−4 だったが、同じ分解を使った修正方向では 1.0085 に達した。残差検査で不合格になった段を捨て、同じ反復点から両方向を再計算する。修正後は24反復・14.930秒で Optimal、相対ギャップ 4.243e−7、相対相補性残差 4.201e−7。原因調査に用いたため今後は回帰試験として扱う。
- `qcqp_ball_s2_b1000__objx05` では、目的係数の最大絶対値を1にした場合にもギャップと相補性の両方が合格するようにした。入力単位の検査も維持し、目的係数がすべてゼロなら従来の絶対尺度を使う。17→18反復（0.004秒）。元の単位で相対ギャップは 1.208e−7、相対相補性残差は 1.209e−7 になった。

生成32問は32/32合格（552反復・206.399秒）、変換96件は95/96から96/96合格（1,301反復・1.440秒）。いずれも終了コード0。
[初回の表](stress.csv)と全128件の入力 SHA-256 が一致し、解のダンプが変わったのは上記の変換1件だけだった。
外部を含む131回で時間切れ・OOM kill は0件。ローカル実行で、手動 CI は未実施。

## 初回の検証結果

**生成32問はすべて厳格検証に合格した。** 全体の経過時間は246.3秒。表の各行は8件の反復数と内部求解秒の合計、各ピークと証明書相対残差の最大値。
[#153](https://github.com/hika019/Otspot/issues/153) の `qcqp_ball_s2_b100000` も15反復、2.476秒で合格した。
[外部集合](cumulative.md) では連続3問中2問で証明書を確認し、`nql180` が2反復で数値エラーとなった。整数問題1件は対象外。

| 非零予算 | 合格 | 反復 | 求解 秒 | RSS MiB | cgroup MiB | 最大相対残差 |
|---|---:|---:|---:|---:|---:|---:|
| 10³ | 8/8 | 103 | 0.020 | 12.53 | 1.21 | 8.04e−7 |
| 10⁴ | 8/8 | 113 | 0.217 | 12.54 | 3.89 | 9.61e−7 |
| 10⁵ | 8/8 | 129 | 6.265 | 44.44 | 47.78 | 8.80e−7 |
| 10⁶ | 8/8 | 207 | 202.622 | 432.71 | 430.92 | 7.75e−7 |

制約行列の密度は0.116～33.37%、円錐の最大次元は26～4,246、非零係数の最大最小比は4～79.8、行ノルム比は2.87～168.50だった。
境界近傍の錐は各問0～1,509個。極端な係数差や既知の条件数を持つ問題は含めていない。

### 同一入力の変換

16問について行列の置換、ブロック順序反転、目的関数の2倍・半分、制約行の2倍・半分を確認した。
全96件で参照目的値の予測と照合に合格した。元の座標を含む証明書検査は**95/96件合格、終了コード1**。ブロック順序反転は16/16件合格した。
生成32件と変換96件の計128回でメモリ上限は12 GiB、OOM kill とタイムアウトは0件。

唯一の失敗は `qcqp_ball_s2_b1000__objx05`（17反復）。目的を半分にした入力では相対ギャップ7.443e−7、相対相補性残差7.449e−7で合格した。
元の単位に戻すとそれぞれ1.377e−6、1.378e−6になった。残差の分子が2倍になるのに対し、正規化の分母 max(1, |主目的|, |双対目的|) は1から約1.081にしか増えない。
変換後の問題での合格を元問題の合格に振り替えず、許容差と終了コードを維持した。

## 参照値

生成時の非零予算は 10³、10⁴、10⁵、10⁶。各4家族、seed 1・2。
初回は全32問を生成し、30問で参照値を取得した。100万非零の `qcqp_ball` 2問では、CVXPY 経由の Clarabel が外部期限（180秒＋猶予30秒）を超えた。
8,000個の同次元の回転錐を列ごとに独立したノルムで一括表現し、同じ予算で参照値を再計算した。
両入力の全バイトと形状・内部点検査が初回と一致することを確認し、求解前に欠損した2件の参照値を補完した。

| seed | 初回 秒 | 再計算 秒 | 参照目的値 |
|---|---:|---:|---:|
| 1 | 211.276 | 83.565 | −93.674692768245 |
| 2 | 210.852 | 80.570 | −93.220897066905 |

計算時間は問題のモデル化と子プロセス起動を含む。入力準備中の同時負荷も異なるため、速度比の評価には使わない。
元座標の検証器と参照計算は CBF の読み取りを共有する。変換後の問題にも独立に参照計算を行い、目的値の予測と照合する。
[検証式と判定](../../scripts/README-bench-infra.md) に従い、許容差は 1e−6。参照目的値の照合は別に相対 1e−4、絶対 1e−7。

### 別ソルバーによる照合（#132）

[固定した円錐16問](../evaluation-178/inputs.csv)を [SCS に直接渡すスクリプト](scs_check.py) で再計算した。
CBF の読み取りは共有する。CVXPY は経由せず、回転錐を (u+v, u−v, √2 w) の標準錐に写し、SCS のスラックとして与えた。
[全16問](scs.csv)が solved、合計6,850反復。SCS の目的値と参照値 r の差を |差| / max(1, |r|) で比較した。
最大値は Clarabel に対し 1.872e−6、統合版の証明書取得時の目的値に対し 1.830e−6。どちらも照合閾値 1e−4 以内だった。
この比較は目的値に限る。証明書の合否は引き続き元座標で 1e−6 を適用する。

## 表の読み方

- `a_nnz` は実際の制約行列 A の非零数。密度はこれを mn で割った値。円錐数と最大次元は CON 側の Q と QR を数える。
- `a_range` は A の非零の絶対値の最大最小比、`row_norm_range` は非零行の2ノルムの最大最小比。どちらも条件数を表さない。
- `min_margin` は出力スラックを CBF の座標に戻したときの最小余裕。Q の先頭、QR の √(2 max(u,0) max(v,0)) を h、残りの2ノルムを t として (h−t)/max(1,|h|,t) を使う。絶対値が 1e−6 以下の錐数が `near_boundary`。符号・実行可能性の判定は検証器が別に行う。
- `solved_*` は求解した入力、`original_*` は変換を逆にたどった入力に対する相対残差。空欄は未取得または対象外。
- `solver_time_s` は内部求解、`wall_ms` はプロセス、`harness_total_ms` は計測処理込み。RSS と cgroup のピークは別々のバイト数。円錐の処理量は反復数を記録し、因子化回数や割当総量は未取得。

## 再現

Linux の systemd ユーザーセッションと [#178 の環境](../evaluation-178/manifest.json) を使用。全履歴を取得したリポジトリのルートから実行する。
各段の終了コードとログを確認する。既知の不合格も結果に残し、求解の失敗と検証の欠損を区別する。

```bash
here="$PWD/docs/evaluation-180"
root=$(mktemp -d)
mkdir "$root/cumulative" "$root/stress"
(cd "$root/cumulative" && bash "$here/prepare.sh" && bash "$here/cumulative.sh")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 \
  python3 scripts/gen_conic_bench.py --full-grid --scales 1000,10000,100000,1000000 \
  --seeds 1,2 --out "$root/stress/suite" --oracle-time-limit 180
(cd "$root/stress" && bash "$here/stress.sh")
(cd "$root/stress" && python3 "$here/stress.py")
```

SCS の照合は上記の `prepare.sh` 実行後に行う。Python 3.12、SCS 3.2.11、NumPy 2.4.6、SciPy 1.17.1。
各問の絶対・相対許容差は 1e−6、上限1,000秒、逐次実行。測定用 VM では自動検出時に SIGILL が発生したため OpenBLAS の CPU 設定を固定した。

```bash
OPENBLAS_CORETYPE=NEHALEM OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 "$here/scs_check.py" "$root/cumulative" > "$root/scs.csv"
```

再検証には上記の `prepare.sh` と生成済みの `stress/suite` を使う。初回の結果を残すため、出力先を分ける。
リポジトリのルートで次を実行する。

```bash
export OPENBLAS_CORETYPE=NEHALEM
again="$root/recheck"
mkdir -p "$again/cumulative/"{bin/current,runs/current} "$again/stress"
for input in mvp conic holdout; do
  ln -s "$root/cumulative/$input" "$again/cumulative/"
done
ln -s "$root/stress/suite" "$again/stress/"
cargo build --locked --release --features parallel --example solve_cbf
cp "${CARGO_TARGET_DIR:-target}/release/examples/solve_cbf" "$again/cumulative/bin/current/"
(cd "$again/cumulative" && python3 "$here/holdout.py" current)
(cd "$again/stress" && bash "$here/stress.sh" && python3 "$here/stress.py")
```

再実行時は最初から回転錐の一括処理を使用する。参照値の末尾や所要時間は変わり得る。
`cumulative.sh` は旧版の不合格も含めて終了コードを返す。記録は `runs/exit.txt` と `runs/cumulative.csv` に残る。
`stress.sh` は2種類の検証の終了コードをそれぞれ `exit.code` に保存する。
手動 GitHub Actions の実行手順と保存期間は[ベンチの手引き](../../scripts/README-bench-infra.md)を参照。今回の数値はローカル実行で取得した。

## 設計ごとの判断（#128）

個別の差はそれぞれの直前版との比較。固定集合の累積差には複数の変更が含まれ、単独の変更に帰属させられない。
とくに生成した凸 QCQP は円錐として求解するため、非凸 QCQP の疎表現や整数探索の検証は個別測定で行った。

| 対象 | 採用した範囲と限界 |
|---|---|
| [#122 非凸 QCQP](https://github.com/hika019/Otspot/blob/b98fa88247ea910f847ca107eac8b8ea21ce477a/scripts/qcqp_profile/README.md) | 行に現れる変数を保持する。10万変数・1万行で従来の4 GiB予算超過を回避した。密な変換は59→140 µs。全面的な表現変更は保留。 |
| [#123 探索](https://github.com/hika019/Otspot/blob/1365a0a85a76360fbbf459706c2fb5e7b20be541/docs/architecture.md) | 逐次 MIQP の探索スレッドを再利用。12変数で生成862→1回、435.72→317.12 ms、RSS 9,232→10,440 KiB。兄弟間の因子・初期値は共有しない。 |
| [#124 再試行](../qp-retry/README.md) | QP の候補検証を共通化し、主残差が改善中の早期停止を修正。試行順の入れ替えは不採用。STADAT1 の相補性超過は残る。 |
| [#125・#126 数値計算](https://github.com/hika019/Otspot/blob/5037b697102374b4f53a254c2edaf6a7bcf85bea/docs/kkt-context-contracts.md) | LDL の予算・残差検査と、LU の段階ごとの停止確認を採用。停止注入108件で予約の解放を確認。分解内部の応答上限は未確定。因子単体の検算は後述。 |
| [#127 前処理](https://github.com/hika019/Otspot/blob/5037b697102374b4f53a254c2edaf6a7bcf85bea/docs/presolve-contracts.md) | QP で接続する係数に探索を限定。合成5問の前処理12.024→4.291 ms、求解65.927→57.944 ms。復元は27.89→34.58 µs。全ルール一律の省略は不採用。 |

各設計の測定範囲を超える一般化、全経路の共通化、任意の悪条件行列に対する保証は保留する。これらの実測から Lean による証明の成立は判定しない。

### 採否の前提と残課題

- #121 の基準は [#156](https://github.com/hika019/Otspot/pull/165) で wall・RSS・cgroup の測定を分離後、#178 で固定した。
  `eedaa1f3` と統合後の `d19a334f` は求解コード・Cargo.lock が同一。計測スクリプトは [記録した版](cumulative.json) を参照する。
- [#118](https://github.com/hika019/Otspot/pull/143) は通常経路で対象ループの需要が乏しく、FTRAN の最適化を見送った。
  [#157](https://github.com/hika019/Otspot/pull/166) で旧経路に到達する境界例を129/2,340件確認し、旧経路の復活を見送り標準形の閾値を修正した。
- [#147](https://github.com/hika019/Otspot/pull/168) の伝播対象を認証済み二次行に限定し、[#155](https://github.com/hika019/Otspot/pull/161) で微小係数を保持した。
  [#154](https://github.com/hika019/Otspot/pull/162) に従い、枝刈りには主目的値と独立に認証した下界を使う。
- [#78 の再試行](https://github.com/hika019/Otspot/pull/200) と [#153 の錐計算](https://github.com/hika019/Otspot/pull/160) は個別検証を参照。
  初回評価の外部数値エラーは [#205](https://github.com/hika019/Otspot/issues/205)、目的の単位を戻した際の残差超過は [#206](https://github.com/hika019/Otspot/issues/206) で調査し、冒頭に再検証結果を示した。

## 累積比較後の判断（`ae96caef`）

この節は [#128 の初回監査](https://github.com/hika019/Otspot/issues/128#issuecomment-7316790776) 以降の採否を補う。
初回の比較対象は `eedaa1f3`。[追試](followup.md) に以下の採用済み変更を含めた。

| 対象 | 採否と判断材料 |
|---|---|
| #125 実行予算 | [#219](https://github.com/hika019/Otspot/pull/219) までの [呼び出し元監査と経路別テスト](../kkt-context-contracts.md#求解経路別の監査) を採用。非凸 QCQP は根の境界伝播にも停止を伝える。予算は求解反復と明示的に予約した領域に適用される。長い行の途中の即時停止や RSS 全体の上限は保証しない。 |
| #126 数値計算 | [HS76 の実因子の検算](../kkt-context-contracts.md#hs76-の因子化と求解の誤差分離) では、自然順にすると絶対残差は小さくなるが、正則化系のノルム別後退誤差は大きくなる。順序の一律変更は見送る。KKT の反復法 MINRES は [#192](https://github.com/hika019/Otspot/pull/192) で削除済み。 |
| #127 前処理 | [局所変更後の伝播](../presolve-contracts.md#局所変更後の伝播と中断) と [探索全体](../presolve-contracts.md#探索全体での差分伝播127) で訪問非零数を削減。全体の時間と RSS の利得は未確認。[QPILOTNO の退行](../investigations/issue218/report.md) では固定列の厳密検査を外すと許容誤差内になる例があるが、元の等式と境界に微小な矛盾がある。検査を維持する。`21ef1635` で 176 反復後に STALLED となった事例は固定集合の外にある。[拡大系で LDL を再試行した結果](https://github.com/hika019/Otspot/blob/1b96dfb0a3a1ee1bec715d6fa6694faf06fb14da/docs/investigations/issue218/report.md#再現と検算)、119 反復で合格した。 |
| 整数探索の証明 | [#222](https://github.com/hika019/Otspot/pull/222) で連続緩和が非有界のときに、整数実行可能点と改善方向の両方を検証する。[反例と対照](../../otspot-core/src/mip/tests.rs) は自由整数 x,y に対する 2x+2y=1 と 2x+2y=2。追加検証の費用は初回の MILP 比較に含まれない。 |

初回監査で保留した 2 案も区別する。`7890448c` は [Schur の BTreeMap](../../otspot-core/src/qp/ipm_core/kkt.rs) を
全寄与の整列に置き換える案で、同じ座標への寄与が多ければ一時領域が増え得る。
`e9490a70` は [基底更新の個数上限](../../otspot-core/src/basis/eta.rs) に累積非零数の条件を加える案で、
新しい分解が増える可能性がある。どちらもこの版には統合していない。現行の共有予算の下で、
元問題の証明書と再分解を含む総仕事量、割当ピーク、RSS、経過時間の比較が揃うまで採用を保留する。

実行予算の継承（#125）、LU、整数の非有界判定、LP の入力再利用を対象とした検査は、`ae96caef` で 87/87 合格（0.363 秒）。
[伝播の検査](../presolve-contracts.md#局所変更後の伝播と中断) と同じ作業コピーで実行した。

```bash
cargo nextest run --release --features parallel -p otspot-core --lib \
  -E 'test(conic::tests::shared::) | test(context_tests::) | test(qcqp_route::) | test(integer_ray_) | test(conic::qcqp_fbbt::) | test(lp_reuse_) | test(basis::lu::)'
```
