# CBLIB SOCP 受入適合性 予備調査 (L6 班への引き継ぎ、軽め)

実行バイナリ: q153-accept branch ビルド
`sha256 9e67eb377996bda83e31acacd7c3d572ea5849348f21d58bb9d912db2e5af1d1`
(commit cc06089a ツリー、`cargo build --release --example solve_cbf`)。
診断 env なし = E00 相当 (本番既定経路)。`--eps 1e-6`、1 問直列、
RSS = RUSAGE_CHILDREN.ru_maxrss (cgroup peak ではない。/usr/bin/time 未導入は
d README R10 と同環境事情)。実行日 2026-12-07。

## 1. 入手済み 22 問題の一覧と構造 (data/cblib_socp)

| 問題 | n (F/L+/L=/QR var) | m (L+/L−/L=/Q/QR) | 備考 |
|---|---|---|---|
| 20_0_1_w … 200_0_1_w (portfolio 系 8) | 2.9k–28.8k (F 少) | 8.8k–87.0k、**L− 多量**、QR 多数 | 100/150/200 は 3.4–7.0MB |
| 20_0_2_w / 50_0_2_w | 同上 | 同上 | |
| 2D-TopOpt-Cantilever_60x40_50 | 67.2k (QR var 33.6k) | 47.9k (L= 38.5k) | 7.2MB・最大級。未実行 (OOM 警戒) |
| 2x3/2x4/2x5_3bars | 37–97 | 49–129 | **PSDCON 節**を含む |
| chainsing-1000-1 | 13.0k (**VAR に QR·8982**) | 10.0k (L= QR対) | VAR QR = 2次錐変数表記 |
| classical_20_0 / 30_0 | 62 / 92 | 105 / 155 (Q 21/31) | 小 |
| nql30 / nql60 | 4.5k / 18.0k (全 F) | 6.4k / 25.4k (Q) | 中 |
| qssp30 | 7.6k (全 F) | 11.3k (Q 7564、**nu≈15k**) | ipm.rs 612 注記の相対 gap 1e-12 級問題 |
| sssd-strong-15-4 / 20-4 | 125 / 145 | 180 / 205 (QR) | 小 |
| syn10m / syn15m / syn20m | 42–80 (全 F) | EXP 節あり | |

## 2. 現状動作サンプル (eps=1e-6)

| 問題 | 状態 | 目的値 | iter | wall | RSS peak |
|---|---|---|---|---|---|
| classical_20_0 | **Optimal** | −8.2295150817e-2 | 23 | 0.02s | 11MB |
| nql30 | **Optimal** | −9.4602831320e-1 | 16 | 0.14s | 11MB |
| sssd-strong-15-4 | **SuboptimalSolution** (20000 iter 打ち切り) | 3.281e5 | 20000 | 34.0s | 11MB |
| 20_0_1_w | **600s 以内に終了せず** (kill) | — | — | >600s | 19MB |
| 20_0_2_w | **1000s 以内に終了せず** (kill) | — | — | >1000s | 19MB |
| 50_0_1_w | **1000s 以内に終了せず** (kill) | — | — | >1000s | 50MB |
| 100_0_1_w | **1000s 以内に終了せず** (kill) | — | — | >1000s | 108MB |
| 150_0_1_w | 起動直後に観測打ち切り (実測なしとして申告) | | | | |
| classical_30_0 | **Optimal** | −7.9814490944e-2 | 21 | 0.05s | 11MB |
| nql60 | **Optimal** | −9.3505289478e-1 | 18 | 0.88s | 39MB |
| qssp30 | **Optimal** | −6.4966732423e0 | 18 | 0.27s | 21MB |
| 2x3_3bars | Unsupported (PSDCON 節) | — | — | 0s | |
| 2x5_3bars | Unsupported (PSDCON 節) | — | — | 0s | |
| syn10m | Unsupported (EXP 円錐 — 対応は F,L+,L−,L=,Q,QR) | — | — | 0s | |

### 2b. 追跡結果 (完了)

小〜中規模 Q 系 (classical 両問 / nql 両問 / qssp30 / sssd) と portfolio 系
(*_w: 20_0_1 / 20_0_2 / 50_0_1 / 100_0_1 実測、150 系は未観測) は上表のとおり。qssp30 (ipm.rs 612
注記の nu≈15k 問題) は現ビルドで 18 iter・Optimal — 注記の相対 gap 1e-12
級症状は再現せず (border 統合後の既定経路で解決している可能性が高い;
因果の断定は本番班側の確認待ち)。

## 3. 受入適合性の所見 (L6 班への申し送り)

1. **検証器側の未対応構造**: 本受入検証器 (acceptance_verify.py) は
   CON の L− 行と VAR の QR (二次錐変数) を明示 reject する。CBLIB の
   portfolio 系 (*_w 8 問・全問が主役級の L− を持つ) と chainsing/TopOpt は
   このままだと検証不能。**L− 実装が必須** (L− 行は s=−(a·x+b)、z∈L+ の
   二重化で既存機械に載る — 実装は容易、sentinel 共み)。VAR QR も
   同様に QR 円錐変数として写像可能。
2. **ソルバ側の現状ギャップ**: (a) PSDCON (3bars 3 問) と EXP (syn 3 問) は
   parser/solver レベルで Unsupported — 受入表の「対象外」として明確に
   分離すべき。(b) portfolio 系は eps=1e-6 で 1000s 級・非収束。これは
   検証器改修の対象ではなく L6 実行計画 (timeout 契約・eps 段階) の判断。
   (c) sssd は max_iter=20000 で SuboptimalSolution — 状態として正直に
   出る (誤 Optimal なし)。
3. **dump 経路**: 上記Unsupported/非収束 run では dump が書かれないため、
   受入検証は「Optimal申告 run のみ」の実行を前提とする (primal-ray 等の
   証明検証はゲート未実装 — 本番 unscale_result 側の再検証に頼る。
   受入級に格上げするなら証明検証も separate task で)。
4. 2D-TopOpt (n=67k、QR var 33.6k) は AGENTS の 18GB 級 RSS 警戒対象と
   推定 (未実行)。L6 では単独・jobs=1・RSS ゲート付きで。
