# Architecture

Otspot は下向きの依存関係を持つレイヤ構成へ移行している。

```text
facade / model / I/O
        ↓
solver algorithms (`otspot-core`) ──→ numerics (`otspot-num`)
```

## レイヤ

- `otspot-num`: sparse storage、AMD、LDL/DD-LDL、Ruiz、KKT backend、
  fixpoint制御 (`run_fixpoint`/`PipelineStop`)、timeout/cancellation。問題型には
  依存しない。
- `otspot-core`: simplex/IPM/MIP/conic と旧公開API。presolveのtransform数学
  (singleton row、bounds tightening 等) はここに同居し、共有するのはfixpointの
  制御セマンティクスのみ — 住所は `otspot-num` に一本化する。旧 `sparse`/`linalg`
  パスは `otspot-num` の互換re-export。
  Ruiz均衡化 (`presolve/scaling.rs`、`conic/equil.rs`、`otspot-num/linalg/ruiz.rs`)
  の sweep ループは対象外: 固定回数上限 + スカラー収束閾値 (`bool` 変化シグナルでは
  ない) で `run_fixpoint` の契約と形が異なり、統一しない。

未publishの間に本番呼び出しゼロだった統一IR (`otspot-ir`、`solve_ir`アダプタ) は
撤去済み。presolve orchestration専用crateだった `otspot-presolve` も解体し、
共有制御ロジックのみ `otspot-num` へ移設した。

比例行・列の削除条件、作業領域と索引の所有権、等式のランク判定と復元については
[Presolve の契約レビュー](presolve-contracts.md) を参照。

KKT の残差検証と因子再利用、SolveContext の資源予約と停止理由は
[数値計算と資源管理の契約レビュー](kkt-context-contracts.md) を参照。

## 緩和問題の所有権と再利用

[設計レビュー #174](https://github.com/hika019/Otspot/issues/174) では、
[共通疎表現 #122](https://github.com/hika019/Otspot/issues/122) が元の係数を所有し、
[求解セッション #123](https://github.com/hika019/Otspot/issues/123) が変換後の状態を所有する。
以下は [ノード緩和 #113](https://github.com/hika019/Otspot/issues/113) の実装条件である。

現行の [MILP と MIQP の緩和](../otspot-core/src/mip/problem.rs) は問題を複製して
ノードの上下限に差し替える。MILP の [LP](../otspot-core/src/problem/mod.rs) では
制約行列を `Arc` で共有する。[QP](../otspot-core/src/qp/problem.rs) では
A・Q の CSC 配列と二次制約の各行も複製する。計測では共有行列の実体を一度だけ数える。

| 所有者と寿命 | 保持するもの |
|---|---|
| 元モデル、求解終了まで | 検証済みの A・Q・各行の二次項、目的係数と定数、制約の向き、元の右辺と上下限、整数指定。元の行列と添字を全 worker が読み取り専用で共有する。 |
| worker のセッション、同じモデルと変換が有効な間 | 元データを借用する solver view、変換した配列、行・列の対応と復元手順、基底、因子、作業領域。変換済みの値を元モデルへ書き戻さない。 |
| ノードまたは試行、復帰まで | 上下限・右辺の変更、局所カットと有効な部分木、試行中の更新。強分枝・再試行・再帰求解は親の状態を保存し、失敗・取消時も復元する。復元を確認できなければセッションを破棄する。 |

更新時は元モデルの識別子、係数・構造の世代、変換後の座標と設定を照合する。
以下は同じ worker で再利用できる上限であり、依存関係を確認できないものは作り直す。

| 変更 | スケーリングと前処理 | 基底と因子 |
|---|---|---|
| 同じ型の上下限、右辺 | 変更値に依存しない倍率のみ保持。依存する削減と復元情報を再計算 | 標準形の列対応が同じなら基底を候補にできる。基本変数値と可行性は再計算。数値因子は対象行列と順序が完全に同じ場合のみ保持。 |
| 固定・解除、有限と無限の切替、行の追加・削除、カット変更 | 標準形、倍率、削減、対応表を再構築 | 基底と因子を破棄。兄弟に局所カットを渡さない。 |
| 非零位置を保つ係数変更 | 値に依存する倍率と削減を再計算 | 基底は座標照合と再因子化後に再検証。数値因子を破棄し、変換後の非零位置と置換が同じ場合だけ記号解析を再利用。 |
| 構造・変換方式・精度変更 | 影響する view と復元情報を再構築 | 旧座標・精度の基底と因子を破棄。許容誤差だけの変更でも受理判定をやり直す。 |

たとえば `x + y = 3` で y を下限に置くと、下限を 0 から 1 に変えた時点で
基本変数 x は 3 から 2 に変わる。同じ基底でも旧解は使えない。
[通常分枝と強分枝のテスト](../otspot-core/src/mip/tests.rs) は有限上限の追加で列対応が
変わる場合を扱う。#113 では兄弟の処理順を逆にし、各ノードを単独で解いた結果と
元座標での可行性・目的値・停止理由を照合する。

[McCormick 緩和 #120](https://github.com/hika019/Otspot/issues/120) では、
[積の組と補助列の対応](../otspot-core/src/qp/global/bound_mccormick.rs) を Q が同じ間だけ共有する。
箱の変更時は積の区間、包絡線の係数・右辺、丸め誤差を更新する。
例えば `w = x²` の下限 l での接線 `w − 2lx ≥ −l²` は l が 1 から 0 になると
x の項が消える。現行の CSC 組立では列の格納位置が変わるため、更新位置も再構築する。
元問題の初期解・基底を変数追加後の LP に渡さず、
[下界の認証条件 #154](https://github.com/hika019/Otspot/issues/154) に従い、
各箱で双対下界を再検証する。認証できない値を枝刈りに使わない。

## 機械ゲート

`Architecture` workflowで以下を検査する。

- レイヤの依存方向とcanonical型・traitの実装所有権
- legacy facadeの薄さと旧実装ディレクトリの再導入
- otspot-core内部コードによる`crate::sparse`/`crate::linalg`/`crate::error::SolverError`/`crate::SolverError`経由の参照（`otspot_num`への直接依存を強制）
- foundation crateとmodule rootのファイルサイズ
- 220行超の関数の新規追加、およびbaseline登録済み長大関数の肥大化（`otspot-core`/`otspot-num`/`otspot-io`/`otspot-model`/`otspot-dev`のsrcを走査）

ゲート本体にもfixture self-testを設ける。既存長大関数の縮小・分割・削除は許可する。

`CscMatrix`/`SparseVec`のstorage field (`col_ptr`/`row_ind`/`values`/`nrows`/`ncols`、`indices`/`len`) は `otspot-num/src/sparse/` 定義側で `pub(crate)` — otspot-core/otspot-io/otspot-model/otspot-dev からの直接dot-accessもstruct-literal構築も、コンパイルエラーとしてRustコンパイラが強制する。旧来はテキストベースの正規表現ratchet (`scripts/check_csc_encapsulation.py`) で「既存箇所は減少のみ許可」を検査していたが、全箇所をアクセサ (`col_ptr()`等) 経由へ移行しフィールドを非公開化したことでratchet自体が不要になり撤去した。
