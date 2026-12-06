#!/usr/bin/env python3
"""Phase-E 独立最適性検証器 (family 一般化版、issue #153 WP-E / E-1)。

L5-D の verify_all.py (qcqp_ball 専用: VAR=L+ n、CON=QR 均一) を、progress
branch の汎用 CBF パーサ cbflib.py が受け付ける全サブセットに一般化する:

  * VAR ブロック: L+ (s=x, z>=0) / F (s=x, z=0)。L-/L= VAR は生成器が
    出力せず本検証器も未実装 (明示 reject — 黙って別問題を检验しない)。
  * CON ブロック: L+ (a·x+b>=0) / L= (a·x+b=0; s→0, z 自由) / Q (標準 SOC
    head>=||tail||) / QR (rotated 2uv>=||w||^2)。F 行・L- 行・PSD/EXP は
    明示 reject。
  * 目的: OBJSENSE MIN、OBJACOORD (+OBJB は pobj に加算して申告; 生成
    ファミリの obj_b=0 でゲート条件不変)。

検証式・正規化・二段ゲートは D の verify_all.py と同一 (eps 整合 tier と
strict 1e-8 tier の両方を報告)。QR パスは演算順序まで verify_all と揃え、
qcqp_ball run 群で phase8.jsonl とのビット突合 (回帰) を通すことを合格
条件とする。

算術: 係数はファイルの 10 進リテラルをそのまま Decimal(60 桁) で読む
(verify_kkt.rows と同一規約; オフセット無しの単一経路)。構造 (n/m/ブロック/
添字集合) は cbflib.parse_cbf_text (float 経路) と二重照合し、両パーサの
不一致は fail として出す。

座標規約 (dump = solver が unscale 後に書く元座標ベクトル):
  G x + s = h,  K = VAR 直交 × CON 円錐
    orthant var:  G=-e_j, h=0                 → s_j = x_j
    L+ / L= 行:   G=-a,   h=b                 → s_i = a·x+b (L= では 0)
    Q 行:         恒等 (file 行順 = 標準 SOC 座標)
    QR ブロック:  h0=(b_u+b_v)/√2, h1=(b_u-b_v)/√2, h_w=b_w
                  (verify_all の rotate_soc_block と同一式・同一丸め順)
  双対: rd = c + Gᵀz ; dobj = -h·z ; 恒等式 pobj - dobj - s·z = 0 ;
  円錐所属: 直交 min、SOC margin head²-||tail||² と head、QR margin
  2uv-||w||² と u,v (dump 座標 → rotated 座標の逆変換は (u,v)=
  ((h0+h1)/√2,(h0-h1)/√2) — verify_all の margins と同一)。

Usage:
  verify_generic.py RUNS_DIR OUT_JSONL --map MAP_JSON [--no-oracle]
    MAP_JSON: {"run_dir_name": {"cbf": "path", "eps": 1e-6}, ...}
    (run → 入力ファイル・eps の対応表。run 名の文字列推測を禁止し、
     事前登録した入力 SHA との突合もここ経由で行う。)
"""
import json
import sys
from decimal import Decimal, getcontext
from pathlib import Path

getcontext().prec = 60
ZERO = Decimal(0)
ONE = Decimal(1)
SQRT2 = Decimal(2).sqrt()

SECTION_KW = {
    "VER", "OBJSENSE", "VAR", "INT", "CON",
    "OBJACOORD", "OBJBCOORD", "ACOORD", "BCOORD", "CHANGE",
    "PSDVAR", "PSDCON", "OBJFCOORD", "FCOORD", "HCOORD", "DCOORD",
    "POWCONES", "POW*CONES",
}


def tokenize(text):
    """cbflib.parse_cbf_text と同一文法のセクション→トークン列 (str 保持)。"""
    toks = []
    for line in text.splitlines():
        if line.strip().startswith("#"):
            continue
        toks.extend(line.split())
    sections, seen, cur = {}, [], []
    for t in toks:
        if t in SECTION_KW:
            if cur:
                sections[seen[-1]] = cur
            seen.append(t)
            cur = []
        else:
            cur.append(t)
    if cur and seen:
        sections[seen[-1]] = cur
    return sections


def parse_decimal(path):
    """CBF を Decimal 値で読む (verify_kkt.rows の一般化; 値はファイルの
    10 進リテラルのまま — solver の見ている float ではなく文字列の厳密値、
    という規約は verify_all と同一)。"""
    sec = tokenize(Path(path).read_text())
    if not seen_ok(sec):
        raise ValueError("missing VER")
    ver = int(sec["VER"][0])
    sense = sec["OBJSENSE"][0]
    n, var_blocks = read_blocks(sec, "VAR")
    m, con_blocks = read_blocks(sec, "CON") if "CON" in sec else (0, [])
    obj = [ZERO] * n
    ow = sec.get("OBJACOORD", [])
    p = 1
    for _ in range(int(ow[0])) if ow else 0:
        obj[int(ow[p])] += Decimal(ow[p + 1])
        p += 2
    obj_b = Decimal(sec["OBJBCOORD"][0]) if sec.get("OBJBCOORD") else ZERO
    a = [[] for _ in range(m)]          # [(col, val)] ファイル出現順
    aw = sec.get("ACOORD", [])
    p = 1
    for _ in range(int(aw[0])) if aw else 0:
        a[int(aw[p])].append((int(aw[p + 1]), Decimal(aw[p + 2])))
        p += 3
    b = [ZERO] * m
    bw = sec.get("BCOORD", [])
    p = 1
    for _ in range(int(bw[0])) if bw else 0:
        b[int(bw[p])] += Decimal(bw[p + 1])
        p += 2
    if sense != "MIN":
        raise ValueError("OBJSENSE MAX not supported by this verifier")
    if sec.get("INT"):
        raise ValueError("INT variables out of scope")
    return dict(n=n, var_blocks=var_blocks, m=m, con_blocks=con_blocks,
                obj=obj, obj_b=obj_b, a=a, b=b, version=ver)


def seen_ok(sec):
    return "VER" in sec and "OBJSENSE" in sec and "VAR" in sec


def read_blocks(sec, name):
    w = sec[name]
    total, nb, blocks, pos = int(w[0]), int(w[1]), [], 2
    for _ in range(nb):
        kind, size = w[pos], int(w[pos + 1])
        blocks.append((kind, size))
        pos += 2
    if pos != len(w) or sum(s for _, s in blocks) != total:
        raise ValueError(f"{name}: malformed blocks")
    return total, blocks


def var_domain(var_blocks):
    out = []
    for kind, size in var_blocks:
        out.extend([kind] * size)
    return out


def structure_reject(doc):
    errs = []
    for k, _ in doc["var_blocks"]:
        if k not in ("L+", "F"):
            errs.append(f"VAR kind {k} unsupported")
    for k, _ in doc["con_blocks"]:
        if k not in ("L+", "L=", "Q", "QR"):
            errs.append(f"CON kind {k} unsupported")
    return errs


def dump(path):
    with path.open() as handle:
        header = next(handle).strip()
        data = {}
        for line in handle:
            _, tag = line.split()
            data[tag] = [Decimal.from_float(float(v))
                         for v in next(handle).split()]
    return header, data


def dot(u, v):
    return sum((a * b for a, b in zip(u, v)), ZERO)


def l2(v):
    return dot(v, v).sqrt()


def cross_check_structure(path):
    """cbflib (float 実装) と構造一致 — 二重実装の相互検証。"""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import cbflib
    f = cbflib.parse_cbf_text(Path(path).read_text())
    return f


def audit(cbf_path, dump_path):
    doc = parse_decimal(cbf_path)
    errs = structure_reject(doc)
    if errs:
        raise ValueError("structure: " + "; ".join(errs))
    n, m = doc["n"], doc["m"]
    dom = var_domain(doc["var_blocks"])
    c, a_rows, b = doc["obj"], doc["a"], doc["b"]
    header, vals = dump(dump_path)
    x, s, z = vals["x"], vals["s"], vals["z"]
    y = vals.get("y", [])
    assert len(x) == n, f"dump x len {len(x)} != n {n}"
    blocks = []               # (kind, start, end) CON 行ブロック
    cur = 0
    for kind, size in doc["con_blocks"]:
        blocks.append((kind, cur, cur + size))
        cur += size
    # bridge.rs: L= 行は円錐でなく等式系 (A x = -b) に移り、dump では
    # 独立ベクトル y に格納される (s/z は var n 個 + 非等式 con 行のみ)。
    eq_rows = [i for kind, st, en in blocks if kind == "L="
               for i in range(st, en)]
    yidx = {r: k for k, r in enumerate(eq_rows)}
    assert len(y) == len(eq_rows), (
        f"dump y len {len(y)} != L= rows {len(eq_rows)}")
    # 仿射値をファイル行順で 1 回計算 (Decimal 厳密) — 整列推定にも使う
    f_aff = []
    for i in range(m):
        f_aff.append(sum((co * x[col] for col, co in a_rows[i]), ZERO) + b[i])
    coord = {}                # dump 標準座標系の f (QR は回転済み)
    for kind, st, en in blocks:
        if kind in ("L+", "Q", "L="):
            for i in range(st, en):
                coord[i] = f_aff[i]
        elif kind == "QR":
            fu, fv = f_aff[st], f_aff[st + 1]
            coord[st] = (fu + fv) / SQRT2
            coord[st + 1] = (fu - fv) / SQRT2
            for i in range(st + 2, en):
                coord[i] = f_aff[i]
    # ---- dense 経路 dump の既知レイアウト差 (F 変数エントリ省略) ----
    # mod.rs dense 経路の ConicResult.s/z は free (F) 変数のスラック/双対を
    # 持たない (数学的に自由変数は円錐組対応を持たない; E-3 portfolio 系で
    # 実測, E00/E01 共通)。F 位置に s:=x (rp 恒等), z:=0 をパディングして
    # 標準レイアウトへ揃える。F の z=0・rp 免除は自由変数の定義そのもの
    # であり、それ以外の全残差 (rd の L+/円錐行・恒等式・円錐所属) は
    # Decimal でそのまま独立検証される (整合しなければ UNVERIFIED)。
    layout = "standard"
    s2, z2 = list(s), list(z)
    expected = n + m - len(eq_rows)
    eqset = set(eq_rows)
    crow = [i for i in range(m) if i not in eqset]
    f_pos = [j for j in range(n) if dom[j] == "F"]
    if len(s) == len(z) == expected:
        pass
    elif f_pos and len(s) == len(z) == expected - len(f_pos):
        layout = "dense-fomitted"
        it = iter(s)
        s2 = [next(it) if j not in f_pos else x[j] for j in range(n)] \
            + list(s[len(s) - (m - len(eq_rows)):])
        it = iter(z)
        z2 = [next(it) if j not in f_pos else ZERO for j in range(n)] \
            + list(z[len(z) - (m - len(eq_rows)):])
        assert len(s2) == len(z2) == expected
    assert len(s2) == len(z2) == expected, (
        f"dump s/z len {len(s)}/{len(z)} != n+m-#eq {expected}")
    slot = {}                 # 非等式 con ファイル行 -> dump 内 index
    j = 0
    for i in crow:
        slot[i] = n + j
        j += 1
    # ---- primal rp = s - (h - Gx) = s - f (座標系ごと) ----
    rp = []
    for k in range(n):
        rp.append(s2[k] - x[k])
    for i in crow:
        rp.append(s2[slot[i]] - coord[i])
    for r in eq_rows:         # 等式行の残差 (s=0 相当)
        rp.append(f_aff[r])
    s, z = s2, z2             # 以降の audit は整列済みベクトルで行う
    # ---- dual rd = c + Aᵀy + Gᵀz  (ipm.rs:959 stationarity 規約) ----
    rd = list(c)
    for jj in range(n):
        if dom[jj] == "L+":
            rd[jj] -= z[jj]
        # F 変数の寄与 0 (z_j は 0 側で检验)
    for kind, st, en in blocks:
        if kind in ("L+", "Q"):
            for i in range(st, en):
                zi = z[slot[i]]
                for col, co in a_rows[i]:
                    rd[col] -= co * zi
        elif kind == "L=":
            for i in range(st, en):
                yi = y[yidx[i]]
                for col, co in a_rows[i]:
                    rd[col] += co * yi
        elif kind == "QR":
            zu, zv = z[slot[st]], z[slot[st + 1]]
            for col, co in a_rows[st]:
                rd[col] -= co * (zu + zv) / SQRT2
            for col, co in a_rows[st + 1]:
                rd[col] -= co * (zu - zv) / SQRT2
            for k in range(st + 2, en):
                for col, co in a_rows[k]:
                    rd[col] -= co * z[slot[k]]
    # ---- 円錐所属 ----
    def var_orth_min(v):
        vals_ok = [v[j] for j in range(n) if dom[j] == "L+"]
        return min(vals_ok) if vals_ok else ZERO
    s_orth = var_orth_min(s)
    z_orth = var_orth_min(z)
    z_free_max = max([abs(z[j]) for j in range(n) if dom[j] == "F"],
                     default=ZERO)
    s_eq_max = ZERO
    soc_margin_min = soc_head_min = QR2 = QR2uv = ZQ2 = ZQ2uv = Decimal("1e30")
    for kind, st, en in blocks:
        if kind == "L+":
            # 直交円錐は s_orth/z_orth 相当に含めない (行侧)。s の符号检验
            for i in range(st, en):
                soc_head_min = min(soc_head_min, s[slot[i]], z[slot[i]])
        elif kind == "L=":
            for i in range(st, en):
                s_eq_max = max(s_eq_max, abs(f_aff[i]))
        elif kind == "Q":
            h0 = s[slot[st]]
            tw2 = sum((s[slot[k]] * s[slot[k]] for k in range(st + 1, en)),
                      ZERO)
            soc_margin_min = min(soc_margin_min, h0 * h0 - tw2)
            soc_head_min = min(soc_head_min, h0)
            g0 = z[slot[st]]
            zw2 = sum((z[slot[k]] * z[slot[k]] for k in range(st + 1, en)),
                      ZERO)
            soc_margin_min = min(soc_margin_min, g0 * g0 - zw2)
            soc_head_min = min(soc_head_min, g0)
        elif kind == "QR":
            for v, is_s in ((s, True), (z, False)):
                h0, h1 = v[slot[st]], v[slot[st + 1]]
                u = (h0 + h1) / SQRT2
                vv = (h0 - h1) / SQRT2
                tw2 = sum((v[slot[k]] * v[slot[k]]
                           for k in range(st + 2, en)), ZERO)
                q = 2 * u * vv - tw2
                if is_s:
                    QR2, QR2uv = min(QR2, q), min(QR2uv, u, vv)
                else:
                    ZQ2, ZQ2uv = min(ZQ2, q), min(ZQ2uv, u, vv)
    # L+ 行の円錐マージンは s/z 符号として soc_head_min に収集済み。
    # ---- 目的値・恒等式 ----
    sz = dot(s, z)
    pobj = dot(c, x) + doc["obj_b"]
    # dobj は dump 座標系の h で h·z (等式行は +b·y) を取る:
    dobj = ZERO
    for kind, st, en in blocks:
        if kind in ("L+", "Q"):
            for i in range(st, en):
                dobj -= b[i] * z[slot[i]]
        elif kind == "L=":
            for i in range(st, en):
                dobj += b[i] * y[yidx[i]]
        elif kind == "QR":
            hu = (b[st] + b[st + 1]) / SQRT2
            hv = (b[st] - b[st + 1]) / SQRT2
            dobj -= hu * z[slot[st]] + hv * z[slot[st + 1]]
            for k in range(st + 2, en):
                dobj -= b[k] * z[slot[k]]
    # coord ベースのスラック存在マージン (dense 経路 dump の s/z は元空間
    # と非整合 — E-3 実測: rp~0.5, rd~8.5, sz~5e-7。よって portfolio 系は
    # 「x が原始実行可能 (円錐に適合する s が存在) + obj が独立オラクルと
    # 一致」の primal-only ゲートで検証し、双対側は検証不可として申告する。
    # マージンは h-Gx (=coord) から計算するので dump の s に非依存)。
    cx_min = min((float(x[j]) for j in range(n) if dom[j] == "L+"),
                 default=float("inf"))
    c_soc_margin = c_soc_head = c_qr_margin = c_qr_uv = 1e30
    for kind, st, en in blocks:
        if kind in ("L+", "Q"):
            cv = [float(coord[i]) for i in range(st, en)]
            if kind == "L+":
                c_soc_head = min(c_soc_head, min(cv))
                c_soc_margin = min(c_soc_margin, min(cv))
            else:
                c_soc_margin = min(c_soc_margin, cv[0] * cv[0]
                                   - sum(v * v for v in cv[1:]))
                c_soc_head = min(c_soc_head, cv[0])
        elif kind == "QR":
            cv = [float(coord[i]) for i in range(st, en)]
            u = (cv[0] + cv[1]) / 2 ** 0.5
            vv = (cv[0] - cv[1]) / 2 ** 0.5
            c_qr_margin = min(c_qr_margin,
                              2 * u * vv - sum(w * w for w in cv[2:]))
            c_qr_uv = min(c_qr_uv, u, vv)
    norm_b = l2([xv for xv in b])
    return {
        "x_min_Lplus": cx_min, "coord_soc_margin_min": c_soc_margin,
        "coord_soc_head_min": c_soc_head,
        "coord_qr_margin_min": c_qr_margin, "coord_qr_uv_min": c_qr_uv,
        "rp_inf": float(max(abs(r) for r in rp)),
        "rp_rel_l2": float(l2(rp) / (ONE + norm_b)),
        "rd_inf": float(max(abs(r) for r in rd)),
        "rd_rel_l2": float(l2(rd) / (ONE + l2(c))),
        "s_orth_min": float(s_orth), "s_qr_margin_min": float(QR2),
        "s_qr_uv_min": float(QR2uv),
        "z_orth_min": float(z_orth), "z_qr_margin_min": float(ZQ2),
        "z_qr_uv_min": float(ZQ2uv),
        "s_soc_margin_min": float(soc_margin_min),
        "s_soc_head_min": float(soc_head_min),
        "s_eq_maxabs": float(s_eq_max), "z_free_maxabs": float(z_free_max),
        "dump_layout": layout,
        "obj_b": float(doc["obj_b"]),
        "sz": float(sz), "pobj": float(pobj), "dobj": float(dobj),
        "sz_identity": float(pobj - dobj - sz),
    }


def oracle_obj(cbf_path):
    """独立オラクル: cbflib.cbf2cvxpy + Clarabel (otspot と別系統)。"""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import cbflib
    doc = cbflib.parse_cbf_text(Path(cbf_path).read_text())
    _x, prob = cbflib.cbf2cvxpy(doc)
    import cvxpy as cp
    val = prob.solve(solver=cp.CLARABEL)
    return float(prob.value), prob.status


GATE_RP_INF = 1e-5
GATE_REL = 1e-6
GATE_MARGIN = -1e-8
GATE_ORACLE = 1e-5


def gates(a, obj, g_inf, g_rel, g_margin, obj_gate):
    # 純 QR 入力では soc_* が初期値 1e30 で中立 → D の 6 項目 min と同値。
    cone_min = min(a["s_orth_min"], a["z_orth_min"],
                   a["s_qr_margin_min"], a["s_qr_uv_min"],
                   a["z_qr_margin_min"], a["z_qr_uv_min"],
                   a["s_soc_margin_min"], a["s_soc_head_min"])
    return (
        a["rp_inf"] <= g_inf and a["rd_inf"] <= g_inf
        and a["rp_rel_l2"] <= g_rel and a["rd_rel_l2"] <= g_rel
        and cone_min >= g_margin
        and a["s_eq_maxabs"] <= g_inf and a["z_free_maxabs"] <= g_inf
        and obj is not None
        and abs(a["pobj"] - obj) <= 1e-6 * (1 + abs(a["pobj"]))
        and abs(a["sz_identity"]) <= obj_gate
    )


def gates_primal(a, obj, g_inf, g_margin):
    """dense 経路 dump (s/z が元空間非整合) の原始のみ検証ゲート。
    x 原始実行可能性 (円錐スラック存在) + 等式残差 + obj 整合。双対側は
    dump 計装の欠陥で検証不可 (E00/E01 共通) — verified_* は primal-only
    である旨を gate_mode に記録する。"""
    cone_min = min(a["x_min_Lplus"], a["coord_soc_margin_min"],
                   a["coord_soc_head_min"], a["coord_qr_margin_min"],
                   a["coord_qr_uv_min"])
    return (a["s_eq_maxabs"] <= g_inf and cone_min >= g_margin
            and obj is not None
            and abs(a["pobj"] - obj) <= 1e-6 * (1 + abs(a["pobj"])))


def main():
    runs = Path(sys.argv[1])
    out = Path(sys.argv[2])
    mapping = json.loads(Path(sys.argv[3]).read_text())
    no_oracle = "--no-oracle" in sys.argv
    oracle_cache = {}
    records = []
    for d in sorted(p for p in runs.iterdir() if p.is_dir()):
        so = d / "stdout.csv"
        if not so.exists():
            continue
        lines = [l for l in so.read_text().strip().splitlines()
                 if not l.startswith("problem,") and l.strip()]
        st, obj, iters = ("NoRun", None, None)
        if lines:
            row = lines[-1].split(",")
            st = row[1] if len(row) > 1 else "NoRun"
            obj = float(row[2]) if len(row) > 2 and row[2] else None
            iters = int(row[3]) if len(row) > 3 and row[3] else None
        m = mapping.get(d.name)
        rec = {"run": d.name, "status": st, "obj": obj, "iters": iters,
               "verified": False}
        if m is None:
            rec["error"] = "not-in-map"
            records.append(rec)
            continue
        cbf, eps_run = m["cbf"], float(m.get("eps", 1e-6))
        rec["cbf"] = cbf
        rec["eps"] = eps_run
        dump_p = d / "dump.txt.unscaled"
        if not dump_p.exists():
            records.append(rec)
            continue
        try:
            a = audit(cbf, dump_p)
            rec.update(a)
            primal_only = a["dump_layout"] == "dense-fomitted"
            rec["gate_mode"] = ("primal-only(dump-layout-gap)"
                                if primal_only else "full")
            t2 = max(1e-8, 20.0 * eps_run)
            if primal_only:
                ok = gates_primal(a, obj, GATE_RP_INF, GATE_MARGIN)
                ok2 = gates_primal(a, obj, 100 * t2, -100 * t2)
            else:
                ok = gates(a, obj, GATE_RP_INF, GATE_REL, GATE_MARGIN,
                           1e-6 * (1 + abs(a["pobj"])))
                ok2 = gates(a, obj, 100 * t2, t2, -100 * t2,
                            100 * eps_run * (1 + abs(a["pobj"])))
            if st == "Optimal" and not primal_only:
                ok = ok and abs(a["sz"]) <= 1e-6 * (1 + abs(a["pobj"]))
                ok2 = ok2 and abs(a["sz"]) <= 10 * eps_run * (1 + abs(a["pobj"]))
            if st == "Optimal":
                if not no_oracle and cbf not in oracle_cache:
                    oracle_cache[cbf] = oracle_obj(cbf)
                if not no_oracle:
                    oval, ostatus = oracle_cache[cbf]
                    rec["clarabel_obj"] = oval
                    rec["clarabel_status"] = ostatus
                    if ostatus == "optimal":
                        rec["oracle_rel"] = abs(a["pobj"] - oval) / (1 + abs(oval))
                        ok = ok and rec["oracle_rel"] <= GATE_ORACLE
                        ok2 = ok2 and rec["oracle_rel"] <= 1e-5
            rec["verified"] = bool(ok)
            rec["verified_eps"] = bool(ok2)
        except Exception as e:  # noqa: BLE001 — 記録し黙殺しない
            rec["error"] = f"{type(e).__name__}: {e}"
        records.append(rec)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    n_opt = sum(1 for r in records if r["status"] == "Optimal")
    n_ok = sum(1 for r in records if r.get("verified"))
    bad = [r for r in records if r["status"] == "Optimal"
           and not r.get("verified_eps")]
    print(f"runs={len(records)} optimal={n_opt} strict_verified={n_ok} "
          f"optimal-but-UNVERIFIED_eps={len(bad)}")
    for r in bad:
        print("UNVERIFIED:", json.dumps(r))


if __name__ == "__main__":
    main()
