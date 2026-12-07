# issue 153 L6 — 最終受入検証ゲート (数式定義と導出)

作成: 検証器改修班 (feat/acceptance-verify-153)。実装:
`scripts/acceptance_verify.py` (自己テスト sentinel 10 件、`--selftest`)。
再集計: `tables/honest_table.csv` / `accept_per_run.csv`。

## 0. 診断期ゲートの何が問題だったか

診断期検証器 (l45/d `verify_all.py`、l45/e `verify_generic.py`) の
「eps 整合 tier」は

```
g_inf = 100·max(1e-8, 20·eps) = 2000·eps   (inf-norm、eps≥1e-7 のとき)
g_rel = max(1e-8, 20·eps)      = 20·eps     (相対 L2)
円錐マージン ≥ −100·t2 (≈ −2000·eps)、|s·z| ≤ 10·eps·(1+|pobj|)
```

で、eps=1e-6 run に対し inf-norm ≤ 2e-3 = **2000·eps** を合格としていた
(ユーザ指摘の根拠)。2 つの構造的誤り:

1. **inf-norm を主ゲートにしている** — 本番 `ipm.rs` は inf-norm を
   ゲートしていない。inf 閾値で eps を語ると、次元数·データ規模に
   よらず必ず松弛化する (b100k run: rd_inf 8.2e-6 = 8·eps だが production
   型正規化 dres は 0.37·eps で eps 以下 — inf だけ見て eps 超と誤認する
   方向の誤りも起きる)。
2. **倍率が eps と独立な定数 (20·100) で、根拠が「宽松にしておく」だった**
   — 本番の終了条件との対応関係が式として存在しない。

## 1. 本番の終了条件 (実読、feat/conic-border-production-153 @cc06089a)

`otspot-core/src/conic/ipm.rs` 主ループ (内部均衡化済み座標・内部形式
`min cᵀx s.t. Ax=b, Gx+s=h, (s,z)∈K×K*`):

```text
nb = 1 + ‖b‖₂,  nc = 1 + ‖c‖₂,  nh = 1 + ‖h‖₂
pres = max( ‖Ax−b‖₂ / nb , ‖Gx+s−h‖₂ / nh )
dres = ‖c + Aᵀy + Gᵀz‖₂ / nc
gap  = s·z / (1 + |cᵀx|)
Optimal ⟺ pres < tol ∧ dres < tol ∧ gap < tol        (ipm.rs:275)
```

`tol = ConicOptions.tol` で、`solve_cbf --eps E` は `ConicOptions{tol:E}`
と `BbOptions{gap_tol:E}` を設定する (`examples/solve_cbf.rs`、既定
`DEFAULT_BENCH_TOL = 1e-6`)。したがって **要求 eps = 本番が満たした
残差閾値そのもの**であり、独立検証の閾値は eps と同オーダーで定義
できる (べき・対数超過は不要)。

注意 (読み取りで確認した契約):
- 判定は反復先頭で、その iterate を `unscale_result` (equil.rs) が元空間へ
  戻して返す。`unscale_result` は Farkas 証明・退行方向のみ元空間で再検証
  し、**Optimal 解の残差は元空間で再検証しない** (equil.rs:306-)。
  よって dump (元空間) の独立残差には unscale 対角増幅 + f64 丸め drift を
  吸収する小幅倍率が必要 → §2 の C_ACCEPT。
- gap の production 側は上片側のみ (`gap < tol`; s·z<0 は無条件通す)。
  受入ゲートは両片側 `|gap| ≤ …` を要求する (より厳しい側なので安全)。

## 2. 受入ゲートの数式定義 (acceptance gate)

検証器は CBF を Decimal 60 桁で再パースし、dump (unscale 後元座標) の
(x,y,z,s) から以下を**独立に**計算する (dump の s/z が dense 経路の
F 欠落レイアウトの場合は §5 の primal-only に回す):

内部形式写像 (bridge 規約、verify_generic と同一):
L+ VAR `s_j=x_j, G=−e_j`; L+/L= 行 `s_i=a·x+b` (L= は等式系へ移り dump の
y に格納、stationarity は `c + Aᵀy + Gᵀz`); Q はファイル行順=標準 SOC
座標; QR は `h₀=(b_u+b_v)/√2, h₁=(b_u−b_v)/√2` (回転は ‖h‖₂ 不変)。

```text
定義 (元空間・Decimal 厳密):
  r_con = (s_j − x_j)_j ⊕ (s_i − (h−Gx)_i)_i        (円錐・変数行残差)
  r_eq  = (a·x+b)_i (L= 行)                          (等式行残差)
  hb    = (b_i)_{i∈L=行},  hh = (b_i)_{i∈非等式円錐行}
  rd    = c + Aᵀy + Gᵀz
  PRES  = max( ‖r_eq‖₂/(1+‖hb‖₂), ‖r_con‖₂/(1+‖hh‖₂) )
  DRES  = ‖rd‖₂/(1+‖c‖₂)
  GAP   = s·z/(1+|cᵀx|)
  M_s   = min( 全円錐ブロックの s マージン )   (直交 min / SOC head−‖t‖
          と head / rotated (u+v)−√((u−v)²+2‖w‖²) と u,v)
  M_z   = 同 z 側、plus F 列 z の abs max、L= の s→0 残差 max

受入ゲート (閾値超え = fail。境界は ≤ で合格):
  (G1) PRES ≤ C_ACCEPT · eps                  … 本番 pres と同一正規化
  (G2) DRES ≤ C_ACCEPT · eps                  … 本番 dres と同一正規化
  (G3) |GAP| ≤ C_ACCEPT · eps                 … 本番 gap の両片側化
  (G4) M_s ≥ −C_CONE · eps · (1+‖hh‖₂)
  (G5) M_z ≥ −C_CONE · eps · max(1, ‖z‖₂)
  (G6) 等式残差 maxabs ≤ C_ACCEPT·eps、F 列 z ≤ C_ACCEPT·eps
  (G7) 自己整合 |pobj − dobj − s·z| ≤ C_ACCEPT · eps · (1+|pobj|)
       (定義恒等式。超えたら dump/パーサ不一致 = 不合格。pobj/dobj は
       OBJBCOORD 定数を双方に含む — 単独に落とすと正当解で誤 fail)
  (G8) 申告値照合 |pobj − obj_reported| ≤ 1e-6·(1+|pobj|)   (eps 非依存)
  (G9) オラクル照合 |pobj − obj_Clarabel|/(1+|obj|) ≤ 1e-5  (eps 非依存)
```

`M_s/M_z` を 1 次スケールで定義する (#153 審査): `h₀²−‖t‖²` や
`2uv−‖w‖²` は apex 近傍で 2 次になるため eps 線形閾値と比較できず、
`√eps` オーダーの所属違反 (例: `z=(0,0,1e-3)` の det 値 `−1e-6`) が
素通りする。det 値は診断期 `diag_replica` 互換欄にのみ残す。

inf-norm はゲートにしない。必要なら導出上界
`‖rd‖∞ ≤ DRES·(1+‖c‖₂)` が G2 から自明に従う (ユーザ例の
`≤ c_p·eps·(1+‖h‖∞)` 型はこの形の派生量であり、独立ゲートではない)。

named 定数 (根拠):

| 定数 | 値 | 根拠 |
|---|---|---|
| `C_ACCEPT` | 2 | 本番 tol は strict `<`、dump は unscale 後元空間 f64。unscale 対角増幅 + f64 drift 用の最小 2 べき。**実測**: 新ゲート再検証した standard-layout Optimal 124 run の max 比率 = dres 0.373 (`d1_b100k_it21_E11`), gap 0.475 (`x_both_1e-6_s2b50000`), pres 1.4e-4, cone/identity 0.035 — すべて 2·eps の 48% 以内。診断期宽松の 2000 に対し 3 桁締めた上で全 Optimal が通る |
| `C_CONE` | 2 | G4/G5 の正規化は §1 の h,z スケールに相対。マージンは円錐内部距離で degree·mu ~ O(eps·‖z‖)。実測マージン超過 0 run (cone_ratio max 0.035) |
| `ORACLE_REL_TOL` | 1e-5 | 独立オラクル (cbflib→cvxpy→Clarabel) 側の f64 経路差の実測上限 2.7e-7 (診断期 regress 114 run) に対し 2 桁の余裕。eps とは無関係な別ソルバ照合なので eps-scaling しない |
| `OBJ_REPORT_TOL` | 1e-6 | solver 申告目的値と Decimal 再計算 pobj の健全性。診断期 strict tier と同じ値を明示的に維持 |

## 3. 判定の 4 値と集計規約

| verdict | 条件 | 「完全検証合格」に含むか |
|---|---|---|
| `full_kkt` | 標準レイアウト dump、G1–G9 全合格 (オラクル optimal 必須) | **含む (このみ)** |
| `primal_only` | dense 経路 F 欠落 dump。原始実行可能 (x 由来スラックで円錐適合・等式残差) + G8 + G9 合格。双対側は dump 計装欠陥で検証不能と申告 | 含まない |
| `oracle_missing` | G1–G8 全合格だが G9 のオラクル値が取得不能/非 optimal | 含まない |
| `fail` | 任一ゲート閾値超え (`fail_reasons` に全超過項目と閾値比) | 含まない |
| `not-applicable` | 非 Optimal status / dump 無し | — |

診断 tier (`diag_*_replica`) は同じ JSONL .record に参考値として入るが、
`make_honest_table.py` の完全検証集計には**一切使われない**
(診断用/最終受入用のコード分離 = ゲート関数の分離
`acceptance_gates*` vs `diag_replica`)。

## 4. 既存結果の再集計 (honest 表)

`tables/honest_table.csv` (family×条件×eps)・`accept_per_run.csv` (run 毎
閾値比・診断 tier 突合)。総括:

```
Optimal 144 (d 67 + e fam 32 + holdout 14 + perm 12 + e5 19)
  full_kkt      124  (診断期 eps tier 合格と完全一致の内訳で、新ゲートでも合格)
  primal_only    20  (qcqp_portfolio 10 + socp_portfolio 10 — dense F 欠落
                      dump。診断期 verified_eps=20 → ゲート分離で降格。
                      dump 出力修正後の再実行で full 検証へ移行可能)
  oracle_missing  0
  fail            0
診断期 tier との差分: downgraded 20 (すべて primal-only 化)、upgraded 0。
診断期 strict 1e-8 tier は 142/144 — 新ゲート (2·eps 相当) との差は
primal_only 20 件の扱いのみで、残りは判定移動ゼロ。
```

重要: **eps=1e-6 相当の残差は元空間でも実際に eps 以下**だった (max
比率 0.48)。診断期に「eps 整合」を主張できなかったのはゲート側の設計
欠陥であり、solber 側の残差水準は要求 eps を production 型正規化で満たし
ていた、というのが訂正後の事実関係。

## 5. dump レイアウト互換 (旧 dump / 新 dump)

dense 経路 dump は F (free) 変数の s/z エントリを持たない (E-3 実測、
mod.rs dense 経路 ConicResult)。検証器は `len(s)==len(z)==
n+m−#eq` なら標準、`len(s)==len(z)==n+m−#eq−#F` なら F 位置に `s:=x,
z:=0` を補完して検証し、`dump_layout=dense-fomitted` として primal-only
に回す。本番が dump 出力を修正した新 dump は `L=` スロットを含む
`len(s)==len(z)==n+m` の **full レイアウト** (#153 審査: 旧検証器はこの
長さを弾いていた)。full は VAR n + CON m の全スロットで、slot 位置 =
ファイル行番号 (eq 行も位置を占める) として full 検証を経る。同一
スクリプトで full / 標準 / dense-F 欠落の 3 レイアウトに対応する。
primal-only 側の x 由来スラックは coord が既に回転後の (u,v,tail) である
として 1 次 margin を直接適用する (det 版はここで二重回転していた)。

## 6. 自己テスト (sentinel)

`python3 scripts/acceptance_verify.py --selftest` (cvxpy 不要 — オラクルは
手作りキャッシュで注入)。14 ケース: exact KKT 正例 (full_kkt)、オラクル
欠損 (oracle_missing)、オラクル不一致 (fail+oracle_rel)、閾値内侧
(full_kkt)、pres/dres/gap/円錐の各単独違反 (fail、fail_reasons のカテゴリ
文字列まで照合)、閾値内外境界 (1±1e-6 の gap で合格/不合格が反転)、
dense-F 欠落レイアウト (primal_only)、full レイアウト + 作用する等式乗数
(y=-1 の dump を検証)、OBJBCOORD ≠ 0 の G7 恒等式、apex 円錐違反
(tail 違反 1e-3 を cone 違反として検出)、coord セクション省略 (zero
初期化)。改悪 (ゲート定数の松弛化・判定順序の潰し) では sentinel が
落ちる。2026-12-07 実行 OK。

## 7. L6 実行運用

L6 の新規実行は §(provenance.md) マニフェスト経由が必須。検証実行:

```
python3 scripts/acceptance_verify.py RUNS_DIR OUT.jsonl --map MAP.json \
    [--oracle-cache 既存verify.jsonl ...]
python3 scripts/make_honest_table.py tables out.csv out.json
```
