# 5系統の比較基準と外部 holdout

[評価計画 #132](https://github.com/hika019/Otspot/issues/132) の [基準測定 #178](https://github.com/hika019/Otspot/issues/178)。
[計測 MVP #121](https://github.com/hika019/Otspot/issues/121) と [計測契約 v2 #156](https://github.com/hika019/Otspot/issues/156) に従い、
`0d3deac` と `99c2c227` のバイナリを後者の生成器・ハーネスで比較した。
調整用34件を求解前に固定した。[manifest](manifest.json) に環境、SHA-256、予算、[入力表](inputs.csv) に集合と参照値、
[実測表](measurements.csv) に版・問題別の結果を保存した。空欄は未取得または対象外。

## 調整用の測定

両版とも34問で Optimal を返し、出力された目的値は版間で一致した。既知値の照合は MVP 18/18、円錐16/16。
**円錐の独立証明書検査は両版とも14/16。** 目的値の一致だけでは解を認証できない。

| 系統 | 問題数 | 内部求解 ms 旧→新 | プロセス wall ms 旧→新 | 反復・処理量（両版共通） |
| --- | ---: | ---: | ---: | --- |
| LP | 6 | 283.040 → 266.455 | 341 → 320 | 単体 LP の反復数は未出力 |
| MILP | 6 | 100.781 → 103.239 | 154 → 153 | 81 ノード、緩和 5,116 反復 |
| QP | 6 | 38.401 → 43.970 | 102 → 104 | 91 反復、因子化 91 回 |
| SOCP | 8 | 90 → 94 | 149 → 157 | 95 反復 |
| 凸 QCQP（QR 錐表現） | 8 | 134 → 141 | 192 → 202 | 119 反復 |

数値は各問1回の合計。ジョブは全て直列で、旧版→新版の順に実行。短時間の差から速度の優劣は結論しない。
MVP は ci の3規模・seed 1,2。LP の既知値は双対構成、QP は KKT 構成、MILP は DP または被覆の双対証明による。
MVP は既定の目的値許容差 1e-5 で照合した。QP 単体の CHECKED[no_ref] は生成器の参照値をハーネスで照合する前の表示。
円錐は ball と portfolio、非零予算 1,000 と 10,000、seed 1,2。CVXPY と Clarabel の参照値を相対 1e-4・絶対 1e-7 で照合した。

時間計測とは別に、同一入力を `--verify-certificate` で再実行した。両版とも次の2問が eps=1e-6 を超え、終了コード1となった。

| ID | 相対ギャップ | 相対相補性残差 |
| --- | ---: | ---: |
| socp_portfolio_s2_b1000 | 2.367061e-6 | 2.367423e-6 |
| qcqp_ball_s2_b1000 | 1.376848e-6 | 1.377877e-6 |

`solve_ms` は求解器が報告した時間、`wall_ms` はプロセス起動から終了回収まで、`harness_total_ms` は収集込み。
円錐の求解時間は秒表示から変換した。生成・parse 時間、割当量、反復数、残差は取得できた項目のみ掲載。
`process_maxrss_bytes` はプロセス RSS 高水位、`cgroup_peak_bytes` は専用 scope の課金ピーク。
後者の final / sampled / unobserved は旧版16/15/3、新版17/15/2。sampled は最終値を保証しない。
両版とも34問で scope を適用し、31問で 12 GiB の上限を読み戻した。残る各3問は実効上限を確認できなかった。
タイムアウト・OOM 終了は両版0件。イベント自体が未観測の各3問では OOM 回数は不明。

## 未使用の外部集合

[CBLIB](https://cblib.zib.de/) の [配布一覧](https://cblib.zib.de/download/all/) から既存の取得対象と重ならない4件を固定した。
初版の `nql90` は [KKT の比較測定](../kkt-context-contracts.md#L159) に使用済みで、保存入力の展開後 SHA-256 も一致した。
このため同系統の `nql180` に交換し、調整用の測定後に外部集合を再固定した。
manifest の `tuning_locked_utc` は調整用の初回固定時刻、`locked_utc` は改訂した入力表の固定時刻。
調整用34件とその実測68件は変更していない。

再選定では旧4件と候補について、全ローカル Git 参照・reflog の履歴、`data/`、保存した測定記録を ID と SHA-256 で検索した。
別名も検出するため、手元の CBF は圧縮されていれば展開し、そのバイト列の SHA-256 を照合した。
配布一覧や取得記録を除くと、採用4件の求解・調整履歴は確認範囲にない。今回もハッシュと CBF ヘッダだけを確認した。
取得時は `source` に ID と `.cbf.gz` を連結し、圧縮時の `gz_sha256` と展開後の `sha256` を入力表と照合する。
集計器は `previously_measured` の ID または展開後ハッシュに一致する外部入力を拒否する。
この一覧には上記の KKT 測定で確認した `nql90` と `qssp60` を登録した。過去の使用例すべてを網羅していないため、候補の追加時には同じ履歴調査を行う。

`10_0_4_w` は整数変数を含む MISOCP、`chainsing-1000-2` は QR、`nql180` と `qssp90` は Q を含む連続 SOCP。
CBF v1 の対応候補であり、整数問題は連続錐向け検証器の対象外。独立な既知最適値は取得していない。
4件の取得失敗・欠損・重複は各0件。データ本体は同梱しない。利用条件は配布元の「Our free and open license policy」に従う。

## 再現

Linux、systemd ユーザーセッション、gh、Rust と [manifest](manifest.json) 記載の Python 環境を使う。
リポジトリのルートで以下を実行する。

```bash
bash docs/evaluation-178/replay.sh
```

[再実行スクリプト](replay.sh) は CI データ検査後に2版のソースを取得し、調整用だけを生成・検査して正規ハーネスで計測する。
出力先は冒頭に表示する一時ディレクトリ。証明書失敗時も結果を保存して非ゼロで終了する。
再ビルド時のバイナリハッシュは `binaries.sha256` に残す。生成した入力は [集計器](collect.py) が実行前に SHA-256 と照合する。
元の実験ディレクトリ（`mvp/`, `conic/`, `runs/` を含む）があれば、`bash docs/evaluation-178/replay.sh --check-records DIR` で求解せず入力と実測表を照合できる。
今回の `--check ci-subset` は合格。任意の全件検査は対象外の osqp_bench_extra が未取得で不合格だった。miplib_2017 も未取得。
生成集合は一括取得スクリプトの対象外で、両生成器の検証を有効にした。

大規模・長時間の判定は [#180](https://github.com/hika019/Otspot/issues/180) に残る。
10万非零予算で報告された [#153](https://github.com/hika019/Otspot/issues/153) の再現や解消は今回判定していない。
