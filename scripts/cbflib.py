#!/usr/bin/env python3
"""cbflib.py — CBF (Conic Benchmark Format) の読み書きと metamorphic 変換 (issue 132)。

gen_conic_bench.py (生成器) と run_metamorphic.py / run_conic_sweep.py (ランナー)
の共通基盤。オラクル (cbf2cvxpy) は「書き出したファイル」を再パースしてモデルを
作るため、生成器の意図と実ファイルの内容の突合が CROSSCHECK に自動で組み込まれる。

受け付けるのは otspot-io cbf parser (otspot-io/src/cbf/parser.rs) が実際に読む
サブセットに合わせる: VER 1-3, OBJSENSE, VAR, INT, CON, OBJACOORD, OBJBCOORD,
ACOORD, BCOORD、円錐種 F/L+/L-/L=/Q/QR。PSD/EXP/POW 系は例外 (Unsupported)。

意味論 (bridge.rs の doc と cblib spec に一致させる):
* 各制約行は仿射式 a·x + b。行を円錐ブロックに纏めると (a·x+b) in cone。
  - L+ : a·x + b >= 0 (行ごとに独立)
  - L- : a·x + b <= 0
  - L= : a·x + b == 0
  - Q  : 1 行目 head、残 tail で head >= ||tail||_2 (t >= 0 は従属)
  - QR : 1,2 行目 head u,v、残 tail w で 2uv >= ||w||_2^2, u,v >= 0
* 空 ACOORD の行 + BCOORD 定数 (= 定数仿射式) を使う。otspot-io の
  parse 経路・otspot conic IPM ともに toy で受理を確認済み (issue 132 第1R)。

変換 (metamorphic) は予測変換が数学的に成立するものだけ:
* perm  : 行・列の置換。円錐構造を保つ (CON ブロック変換として: 列は全
  ブロック横断で同時、L 系行は同種の間で、Q ブロックは head を固定し tail
  内部のみ、QR は u,v を固定し tail 内部のみ、ブロック境界は動かさない)。
  最適値は不変。VAR 側に Q/QR 円錐を持つ入力は apply_permutation が
  ValueError で明示 reject する (VAR 円錐の head/block 帰属を保つ置換群は
  未実装 — 対象需要がなく、kind グループ化のみは偽 metamorphic FAIL の
  源。README 既知の限界参照、PR#151 N2)。
* objscale(alpha>0): 目的関数係数 (OBJACOORD と OBJBCOORD) を alpha 倍。
  最適値は alpha 倍。
* rowsscale(alpha>0): 制約の ACOORD/BCOORD を alpha 倍。実現可能集合が
  逐点同一 (a·x+b in K ⟺ alpha(a·x+b) in K、K は錐) なので最適値は不変。
  目的関数は触らない。
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

CONE_KINDS = ("F", "L+", "L-", "L=", "Q", "QR")
ORTHOTANT_KINDS = ("F", "L+", "L-", "L=")
SUPPORTED_SECTIONS = {
    "VER", "OBJSENSE", "VAR", "INT", "CON",
    "OBJACOORD", "OBJBCOORD", "ACOORD", "BCOORD", "CHANGE",
}
UNSUPPORTED_SECTIONS = {
    "PSDVAR", "PSDCON", "OBJFCOORD", "FCOORD", "HCOORD", "DCOORD",
    "POWCONES", "POW*CONES",
}


class CbfError(ValueError):
    """CBF の読み書き・構造検証・サポート範囲の失敗 (Rust 側の CbfError
    対応物)。ValueError 由来 — 入力ドメイン違反を呼び出し側が通常の
    引数エラーとして捕捉できる (PR#151 N2/N3 の明示 reject 契約)。"""


@dataclass
class CbfDoc:
    """CBF ファイル 1 件のメモリ内表現 (重複エントリなしを parse が保証)。"""

    n: int
    var_blocks: list  # [(kind, size), ...] sizes 合計 == n
    m: int
    con_blocks: list  # [(kind, size), ...] sizes 合計 == m
    obj_a: dict = field(default_factory=dict)      # var -> coeff
    obj_b: float = 0.0
    a_coord: dict = field(default_factory=dict)    # (row, col) -> coeff
    b_coord: dict = field(default_factory=dict)    # row -> const
    integers: set = field(default_factory=set)
    maximize: bool = False
    version: int = 1

    @property
    def nnz(self) -> int:
        return len(self.a_coord)

    def con_row_blocks(self) -> list:
        """CON 行番号の [(kind, start, end), ...] 展開。"""
        out, cur = [], 0
        for kind, size in self.con_blocks:
            out.append((kind, cur, cur + size))
            cur += size
        return out

    def var_domain(self) -> list:
        """変数番号ごとの VAR 円錐種 (F なら境界なし)。"""
        out, cur = [], 0
        for kind, size in self.var_blocks:
            out.extend([kind] * size)
            cur += size
        return out


def num(v: float) -> str:
    return repr(float(v))


def parse_cbf_text(text: str) -> CbfDoc:
    """otspot-io parser.rs と同じ文法でトークン列を読む (コメントは行頭 #)。"""
    tokens: list[str] = []
    for line in text.splitlines():
        if line.strip().startswith("#"):
            continue
        tokens.extend(line.split())
    i = 0
    sections: dict[str, list[str]] = {}
    current: list[str] = []
    seen: list[str] = []
    for tok in tokens:
        if tok in SUPPORTED_SECTIONS or tok in UNSUPPORTED_SECTIONS:
            if current:
                sections[seen[-1]] = current
            if tok in UNSUPPORTED_SECTIONS:
                raise CbfError(f"unsupported section '{tok}'")
            seen.append(tok)
            current = []
        else:
            current.append(tok)
    if current and seen:
        sections[seen[-1]] = current
    # 文法的にセクション番号が先頭に来る入力のみ受け付ける (生成器の出力も
    # この形。Rust parser はトークン逐次読みだが、ベンチ生成 CBF は全て
    # 「キーワード → 語群」の並びなのでこの分離で意味は同一)。
    if not seen or seen[0] != "VER":
        raise CbfError("missing VER section")

    def words(sec: str) -> list[str]:
        return sections.get(sec, [])

    ver = words("VER")
    if len(ver) != 1:
        raise CbfError("VER must have exactly one token")
    version = int(ver[0])
    if not 1 <= version <= 3:
        raise CbfError(f"unsupported VER {version}")
    sense = words("OBJSENSE")
    if len(sense) != 1 or sense[0] not in ("MIN", "MAX"):
        raise CbfError("OBJSENSE must be MIN or MAX")
    maximize = sense[0] == "MAX"

    def read_blocks(sec: str):
        w = words(sec)
        if len(w) < 2:
            raise CbfError(f"{sec}: missing header")
        total = int(w[0])
        nb = int(w[1])
        blocks = []
        pos = 2
        s = 0
        for _ in range(nb):
            kind, size = w[pos], int(w[pos + 1])
            if kind not in CONE_KINDS:
                raise CbfError(f"{sec}: cone type '{kind}' not supported")
            s += size
            blocks.append((kind, size))
            pos += 2
        if pos != len(w) or s != total:
            raise CbfError(f"{sec}: block sizes sum {s} != total {total}")
        return total, blocks

    if "VAR" not in sections:
        raise CbfError("missing VAR section")
    n, var_blocks = read_blocks("VAR")
    m, con_blocks = (read_blocks("CON") if "CON" in sections else (0, []))

    def read_index(v: str, limit: int, what: str) -> int:
        j = int(v)
        if not 0 <= j < limit:
            raise CbfError(f"{what}: index {j} out of range {limit}")
        return j

    integers = set()
    iw = words("INT")
    if iw:
        cnt = int(iw[0])
        if len(iw) != 1 + cnt:
            raise CbfError(f"INT: declared {cnt} entries, found {len(iw) - 1}")
        p = 1
        for _ in range(cnt):
            integers.add(read_index(iw[p], n, "INT"))
            p += 1

    obj_a: dict[int, float] = {}
    ow = words("OBJACOORD")
    if ow:
        cnt = int(ow[0])
        if len(ow) != 1 + 2 * cnt:
            raise CbfError(f"OBJACOORD: declared {cnt} entries, "
                           f"found {(len(ow) - 1) // 2}")
        p = 1
        for _ in range(cnt):
            v = read_index(ow[p], n, "OBJACOORD")
            if v in obj_a:
                raise CbfError(f"OBJACOORD: duplicate variable {v}")
            obj_a[v] = float(ow[p + 1])
            p += 2
    objb = words("OBJBCOORD")
    if len(objb) > 1:
        raise CbfError("OBJBCOORD takes exactly one value")
    obj_b = float(objb[0]) if objb else 0.0

    a_coord: dict[tuple[int, int], float] = {}
    aw = words("ACOORD")
    if aw:
        cnt = int(aw[0])
        if len(aw) != 1 + 3 * cnt:
            raise CbfError(f"ACOORD: declared {cnt} entries, "
                           f"found {(len(aw) - 1) // 3}")
        p = 1
        for _ in range(cnt):
            r = read_index(aw[p], m, "ACOORD row")
            c = read_index(aw[p + 1], n, "ACOORD var")
            if (r, c) in a_coord:
                raise CbfError(f"ACOORD: duplicate entry ({r}, {c})")
            a_coord[(r, c)] = float(aw[p + 2])
            p += 3
    b_coord: dict[int, float] = {}
    bw = words("BCOORD")
    if bw:
        cnt = int(bw[0])
        if len(bw) != 1 + 2 * cnt:
            raise CbfError(f"BCOORD: declared {cnt} entries, "
                           f"found {(len(bw) - 1) // 2}")
        p = 1
        for _ in range(cnt):
            r = read_index(bw[p], m, "BCOORD row")
            if r in b_coord:
                raise CbfError(f"BCOORD: duplicate row {r}")
            b_coord[r] = float(bw[p + 1])
            p += 2
    return CbfDoc(n=n, var_blocks=var_blocks, m=m, con_blocks=con_blocks,
                  obj_a=obj_a, obj_b=obj_b, a_coord=a_coord, b_coord=b_coord,
                  integers=integers, maximize=maximize, version=version)


def emit_cbf(doc: CbfDoc, header_comment: str = "") -> str:
    """決定論的な CBF テキスト (ACOORD は (row, col) 全順序でソート)。"""
    lines: list[str] = []
    if header_comment:
        lines += [f"# {c}".rstrip() for c in header_comment.splitlines()]
    lines += ["VER", str(doc.version), "OBJSENSE", "MAX" if doc.maximize else "MIN"]
    lines += ["VAR", f"{doc.n} {len(doc.var_blocks)}"]
    lines += [f"{k} {s}" for k, s in doc.var_blocks]
    if doc.integers:
        ints = sorted(doc.integers)
        lines += ["INT", str(len(ints))] + [str(v) for v in ints]
    lines += ["CON", f"{doc.m} {len(doc.con_blocks)}"]
    lines += [f"{k} {s}" for k, s in doc.con_blocks]
    obj = sorted(doc.obj_a.items())
    lines += ["OBJACOORD", str(len(obj))]
    lines += [f"{v} {num(c)}" for v, c in obj]
    if doc.obj_b != 0.0:
        lines += ["OBJBCOORD", num(doc.obj_b)]
    ac = sorted(doc.a_coord.items())
    lines += ["ACOORD", str(len(ac))]
    lines += [f"{r} {c} {num(v)}" for (r, c), v in ac]
    bc = sorted(doc.b_coord.items())
    if bc:
        lines += ["BCOORD", str(len(bc))]
        lines += [f"{r} {num(v)}" for r, v in bc]
    return "\n".join(lines) + "\n"


# ============================================================================
# metamorphic transforms
# ============================================================================

def _clone(doc: CbfDoc) -> CbfDoc:
    return CbfDoc(n=doc.n, var_blocks=list(doc.var_blocks), m=doc.m,
                  con_blocks=list(doc.con_blocks), obj_a=dict(doc.obj_a),
                  obj_b=doc.obj_b, a_coord=dict(doc.a_coord),
                  b_coord=dict(doc.b_coord), integers=set(doc.integers),
                  maximize=doc.maximize, version=doc.version)


def has_var_side_cones(doc: CbfDoc) -> bool:
    """VAR block に Q/QR を含むか (変数領域そのものが円錐)。

    perm (apply_permutation) とオラクル (cbf2cvxpy) の両者がこの入力を
    明示 reject する根拠の共通判定 (PR#151 N2/N3)。自己生成 suite の全
    家族は VAR が L+/F のみ (CON 形) で、この判定は偽となる。
    """
    return any(kind in ("Q", "QR") for kind, _ in doc.var_blocks)


def cone_respecting_row_perm(doc: CbfDoc, rng: random.Random) -> list[int]:
    """CON 行の置換 (new_of_old を返す)。円錐構造を保つルール:
    * F/L+/L-/L= の行は同種行间でのみ移動 (意味の变化なし)。
    * Q ブロック: head (先頭行) は不動、tail 行はブロック内部で置換
      (||tail|| は成分順に不変)。
    * QR ブロック: u, v (先頭 2 行) は不動、tail はブロック内部で置換。
    * ブロック境界・ブロック順序は動かさない。
    """
    new_of_old = [0] * doc.m
    orth_by_kind: dict[str, list[int]] = {k: [] for k in ORTHOTANT_KINDS}
    slots_by_kind: dict[str, list[int]] = {k: [] for k in ORTHOTANT_KINDS}
    for kind, start, end in doc.con_row_blocks():
        if kind in ORTHOTANT_KINDS:
            orth_by_kind[kind].extend(range(start, end))
            slots_by_kind[kind].extend(range(start, end))
    for kind, rows in orth_by_kind.items():
        slots = slots_by_kind[kind]
        shuffled = list(rows)
        rng.shuffle(shuffled)
        for slot, old in zip(slots, shuffled):
            new_of_old[old] = slot
    for kind, start, end in doc.con_row_blocks():
        if kind == "Q":
            fixed, tail = [start], list(range(start + 1, end))
        elif kind == "QR":
            fixed, tail = [start, start + 1], list(range(start + 2, end))
        else:
            continue
        for j, old in enumerate(fixed):
            new_of_old[old] = fixed[j]
        rng.shuffle(tail)
        for slot, old in zip(list(range(start + len(fixed), end)), tail):
            new_of_old[old] = slot
    if sorted(new_of_old) != list(range(doc.m)):
        raise CbfError("internal: row permutation is not a bijection")
    return new_of_old


def col_perm(doc: CbfDoc, rng: random.Random) -> list[int]:
    """変数の全置換 (new_of_old)。VAR 領域は直交種 (L+/L-/L=/F) のみ想定。
    (kind 別グループ化が安全なのは直交領域だけ — VAR 側 Q/QR は呼び出し側
    の apply_permutation が has_var_side_cones で先に reject する)。"""
    domains = doc.var_domain()
    groups: dict[str, list[int]] = {}
    for v, kind in enumerate(domains):
        groups.setdefault(kind, []).append(v)
    new_of_old = [0] * doc.n
    for kind, cols in groups.items():
        shuffled = list(cols)
        rng.shuffle(shuffled)
        for slot, old in zip(sorted(cols), shuffled):
            new_of_old[old] = slot
    return new_of_old


def apply_permutation(doc: CbfDoc, seed: int) -> CbfDoc:
    """行・列置換を同時適用した新文書 (最適値は不変が予測)。

    VAR 側に Q/QR 円錐を持つ入力は ValueError で明示 reject する
    (PR#151 N2)。円錐保存置換は CON ブロック変換のみサポート — kind
    グループ化のみの列置換は VAR 円錐の head を tail へ動かし block を
    跨げる (bot 実測: optimum 1 の入力が optimum -1 の偽問題になり
    structure check も素通り = 偽 metamorphic FAIL)。VAR 円錐の
    head/block 帰属を保つ置換群は対象需要がないため不採用 (README 既知の
    限界)。VAR 側円錐入力には perm 変換を使わないこと。
    """
    if has_var_side_cones(doc):
        raise CbfError("円錐保存置換は CON ブロック変換のみサポート。"
                       "VAR 側 Q/QR 円錐入力には perm 変換を使わないこと")
    rng = random.Random(seed)
    rmap = cone_respecting_row_perm(doc, rng)
    cmap = col_perm(doc, rng)
    out = _clone(doc)
    out.a_coord = {(rmap[r], cmap[c]): v for (r, c), v in doc.a_coord.items()}
    out.b_coord = {rmap[r]: v for r, v in doc.b_coord.items()}
    out.obj_a = {cmap[v]: c for v, c in doc.obj_a.items()}
    return out


def reverse_constraint_blocks(doc: CbfDoc) -> CbfDoc:
    """Reverse the CON block order without permuting any cone internally."""
    out = _clone(doc)
    out.con_blocks.reverse()
    rows = [doc.m - hi + j for _, lo, hi in doc.con_row_blocks()
            for j in range(hi - lo)]
    out.a_coord = {(rows[r], c): v for (r, c), v in doc.a_coord.items()}
    out.b_coord = {rows[r]: v for r, v in doc.b_coord.items()}
    return out


def scale_objective(doc: CbfDoc, alpha: float) -> CbfDoc:
    """目的係数を alpha 倍 (alpha > 0)。最適値は alpha 倍が予測。"""
    if alpha <= 0:
        raise CbfError("objective scale must be > 0")
    out = _clone(doc)
    out.obj_a = {v: c * alpha for v, c in doc.obj_a.items()}
    out.obj_b = doc.obj_b * alpha
    return out


def scale_rows(doc: CbfDoc, alpha: float) -> CbfDoc:
    """制約 ACOORD/BCOORD を alpha 倍 (alpha > 0)。実現可能集合が逐点同一
    なので最適値は不変が予測。目的関数は不変。"""
    if alpha <= 0:
        raise CbfError("row scale must be > 0")
    out = _clone(doc)
    out.a_coord = {k: v * alpha for k, v in doc.a_coord.items()}
    out.b_coord = {r: v * alpha for r, v in doc.b_coord.items()}
    return out


# ============================================================================
# independent oracle bridge (cvxpy)
# ============================================================================

def cbf2cvxpy(doc: CbfDoc):
    """CbfDoc を cvxpy の等価モデルへ (独立オラクル用、import cvxpy 前提)。

    VAR 側に Q/QR 円錐を持つ入力は構築前に関係例外 (CbfError) で reject
    する (PR#151 N3)。下の変換ループは VAR 領域の直交種のみ制約化でき、
    Q/QR を自由変数に落とすと別問題 (非有界化) を黙って解く。cvxpy の
    Soc で足す案はオラクルの正しさの証明負担が増えるため不採用。

    意味論は cbflib docstring の通り。QR は
    `(u+v)/sqrt(2) >= ||(w, (u-v)/sqrt(2))||` の標準円錐等価へ変換する
    (cvxpy の DCP は rotate 円錐アトムに素直に反応しないため、常に標準
    norm で書く)。

    行式は (row, col) ごとに Python 側で足し込まず、単一の scipy 稀疏
    行列を 1 回 `A @ x` にコンパイルしてスライスで取る。10^5 nnz 級で
    行あたり数千項の add chain を作ると cvxpy の式構築自体が数分オーダー
    に化ける (10^6 smoke で実測)。
    """
    if has_var_side_cones(doc):
        raise CbfError("オラクルは VAR 側 Q/QR 円錐入力を構築前に reject "
                       "(自由変数化は別問題を解くことになる)")
    from itertools import groupby
    import cvxpy as cp
    import numpy as np
    from scipy.sparse import coo_matrix

    x = cp.Variable(doc.n)
    if doc.a_coord:
        keys = list(doc.a_coord)
        A = coo_matrix(([doc.a_coord[k] for k in keys],
                        ([k[0] for k in keys], [k[1] for k in keys])),
                       shape=(doc.m, doc.n)).tocsr()
    else:
        A = coo_matrix((doc.m, doc.n)).tocsr()
    b = np.zeros(doc.m)
    for r, v in doc.b_coord.items():
        b[r] = v
    Ax = A @ x + b
    cons = []
    for v, kind in enumerate(doc.var_domain()):
        if kind == "L+":
            cons.append(x[v] >= 0)
        elif kind == "L-":
            cons.append(x[v] <= 0)
        elif kind == "L=":
            cons.append(x[v] == 0)
    inv = 1.0 / math.sqrt(2.0)
    def group_key(block):
        kind, start, end = block
        return kind, end - start

    for (kind, size), blocks in groupby(doc.con_row_blocks(), group_key):
        if kind == "QR":
            # Share the affine expression across equal-sized consecutive cones.
            # Each column is one cone, with its own norm and right-hand side.
            spans = list(blocks)
            start, end = spans[0][1], spans[-1][2]
            data = cp.reshape(Ax[start:end], (size, len(spans)), order="F")
            u, v = data[0:1, :], data[1:2, :]
            diff = (u - v) * inv
            tail = cp.vstack([data[2:, :], diff]) if size > 2 else diff
            cons.append(cp.norm(tail, axis=0, keepdims=True) <= (u + v) * inv)
            continue
        for _, start, end in blocks:
            if kind == "L+":
                cons.append(Ax[start:end] >= 0)
            elif kind == "L-":
                cons.append(Ax[start:end] <= 0)
            elif kind == "L=":
                cons.append(Ax[start:end] == 0)
            elif kind == "Q":
                head = Ax[start]
                if end - start > 1:
                    cons.append(cp.norm(Ax[start + 1:end]) <= head)
                else:
                    cons.append(head >= 0)
    cvec = np.zeros(doc.n)
    for v, val in doc.obj_a.items():
        cvec[v] = val
    obj = cp.Minimize(cvec @ x + doc.obj_b) if not doc.maximize else \
        cp.Maximize(cvec @ x + doc.obj_b)
    return x, cp.Problem(obj, cons)


def check_cbf_structure(doc: CbfDoc) -> list[str]:
    """生成・変換後の自己診断 (構造不変条件)。問題点リストを返す (空 = OK)。"""
    errs: list[str] = []
    if sum(s for _, s in doc.var_blocks) != doc.n:
        errs.append("VAR block sizes != n")
    if sum(s for _, s in doc.con_blocks) != doc.m:
        errs.append("CON block sizes != m")
    for (r, c) in doc.a_coord:
        if not (0 <= r < doc.m and 0 <= c < doc.n):
            errs.append(f"ACOORD index out of range: ({r}, {c})")
    for r in doc.b_coord:
        if not 0 <= r < doc.m:
            errs.append(f"BCOORD index out of range: {r}")
    for v in doc.obj_a:
        if not 0 <= v < doc.n:
            errs.append(f"OBJACOORD index out of range: {v}")
    if any(v == 0.0 for v in doc.a_coord.values()):
        errs.append("ACOORD contains explicit zeros")
    # 予測変換が成立する範囲 (issue 132 第1R スコープ) は連続問題のみ。
    if doc.integers:
        errs.append("integer variables present (MISOCP out of scope)")
    return errs
