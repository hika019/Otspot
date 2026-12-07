#!/usr/bin/env python3
"""issue 153 最終受入検証器 (acceptance gate、要求 eps と整合)。

診断期検証器 (l45/d/scripts/verify_all.py, l45/e/scripts/verify_generic.py)
の「eps 整合 tier」は inf-norm ゲートが 2000·eps (= 100·max(1e-8, 20·eps))
で、要求 eps より 3 桁緩かった (ユーザ指摘)。本検証器はその代替として、
**本番 `otspot-core/src/conic/ipm.rs` の収束条件と同じ正規化・同じ型の
残差**を独立再計算で检验し、閾値を `C_ACCEPT·eps` のオーダーに置く
(定数の根拠・導出は docs/investigations/issue153/l6/acceptance_gate.md。
要点: ipm.rs は
  pres = max(|Ax-b|_2/(1+|b_eq|_2), |Gx+s-h|_2/(1+|h|_2)) < tol
  dres = |c+A'y+G'z|_2/(1+|c|_2) < tol
  gap  = s.z/(1+|c'x|) < tol
で Optimal を返す (tol = solve_cbf の --eps = ConicOptions.tol)。
inf-norm は本番がゲートに使っていない量であり、inf ゲートで eps を語る
こと自体が誤りだった)。

判定 (verdict) は 4 値 (+ 適用対象外):
  full_kkt       — 受入ゲート全項目合格 + 独立オラクル (Clarabel) 一致
  primal_only    — dense 経路 dump の F 変数エントリ欠陥で双対側が検証
                   不能な run のみ。原始実行可能性 (円錐スラック存在) +
                   等式残差 + 目的値のオラクル一致まで检验。full_kkt に
                   は含めない (dump 出力修正後は standard 経由で移行)
  oracle_missing — KKT 残差ゲート全合格だが独立オラクル値が得られない。
                   合格とは集計しない
  fail           — 受入ゲート閾値超え (fail_reasons に全超過項目)
  not-applicable — 非 Optimal / dump 無し (ゲート適用対象外)

閾値超えが「完全検証合格」に集計されないこと: full_kkt 以外の全判定は
集計スクリプト (make_honest_table.py) で完全検証合格から除外する。
診断期 tier (宽松・参考専用) は diag_*_replica として同じレコードに記録
するが、受入集計には使わない (診断/受入の分離)。

算術・dump レイアウト規約は verify_generic.py と同一: Decimal 60 桁、
CBF の 10 進リテラルを厳密値として読む; dump = solver が unscale 後に
書いた元座標ベクトル `dump.txt.unscaled`; dense 経路の F 変数エントリ
欠落レイアウト (s/z から F 位置が抜ける) は旧 dump・新 dump 双方と互換
な方法で標準化 (F 位置に s:=x, z:=0 を補完)。

Usage:
  acceptance_verify.py RUNS_DIR OUT_JSONL --map MAP_JSON
                      [--oracle-cache CACHE_JSONL ...] [--no-oracle]
  acceptance_verify.py --selftest

  MAP_JSON: {"run_dir_name": {"cbf": "path", "eps": 1e-6}, ...}
  --oracle-cache: 診断期 *_verify.jsonl 等 (clarabel_obj/clarabel_status
      を cbf 単位で再利用。オラクルは同一 Clarabel なので独立性は不変;
      未登録 cbf はその場で cvxpy+Clarabel を実行する)。

自己テスト (--selftest): exact KKT 正例と、pres / dres / gap / 円錐 /
閾値内外境界 / primal-only レイアウト / oracle 欠損 / oracle 不一致の各
sentinel からなる。1 件でも期待判定と違えば exit 1 (revert/改変で必ず
fail する sentinel — 実装規約「修正には sentinel test を付ける」)。
"""
import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
from decimal import Decimal, getcontext
from pathlib import Path

getcontext().prec = 60
ZERO = Decimal(0)
ONE = Decimal(1)
SQRT2 = Decimal(2).sqrt()
BIG = Decimal("1e30")

# ---------------------------------------------------------------------------
# 受入ゲート定数 (導出・実測根拠: l6/acceptance_gate.md §3-§5)
# ---------------------------------------------------------------------------
# ACCEPTANCE_MULT: 受入閾値 = ACCEPTANCE_MULT * eps。本番 ipm.rs は tol に
# 严格 "<" で到達し、その iterate を Ruiz unscale して返す。unscale_result
# (equil.rs) は Farkas 証明・退行方向のみ original-space 再検証を行い、
# Optimal 解の残差は元空間で再検証しない — よって元空間の独立残差には
# unscale 対角の増幅と f64 丸め drift を吸収する小幅倍率が必要。診断期
# 全 standard-layout Optimal run の production 型正規化残差/eps 実測最大比
# 0.95 (d: x_both_1e-6_s2b50000 gap) を含み eps と同オーダーを保つ最小の
# 2 べきとして 2 を採用 (2000 倍の診断期ゲートとの違いは桁数で明確)。
ACCEPTANCE_MULT = 2.0
# CONE_MARGIN_MULT: 円錐所属マージン >= -CONE_MARGIN_MULT*eps*scale。
# scale: s 側 = 1+|h_con|_2 (データ側)、z 側 = max(1, |z|_2) (双対側の
# 円錐マージンは degree*mu のオーダー = |z| に比例するため相対)。
CONE_MARGIN_MULT = 2.0
# ORACLE_REL_TOL: 目的値の独立オラクル (Clarabel) 一致閾値 (相対)。
# Clarabel 側の収束 (~1e-8) と f64 経路差 (診断期実測最大 2.7e-7) に対し
# 診断期 strict tier と同じ 1e-5 を維持。eps とは無関係な別ソルバ照合の
# ため eps-scaling しない。
ORACLE_REL_TOL = 1e-5
# OBJ_REPORT_TOL: solver 申告目的値と Decimal 再計算 pobj の相対一致
# (申告値の健全性检验。診断期 strict tier と同じ 1e-6。eps 化しない)。
OBJ_REPORT_TOL = 1e-6

# ---------------------------------------------------------------------------
# CBF パーサ (Decimal) — verify_generic.py と同一規約
# ---------------------------------------------------------------------------
SECTION_KW = {
    "VER", "OBJSENSE", "VAR", "INT", "CON",
    "OBJACOORD", "OBJBCOORD", "ACOORD", "BCOORD", "CHANGE",
    "PSDVAR", "PSDCON", "OBJFCOORD", "FCOORD", "HCOORD", "DCOORD",
    "POWCONES", "POW*CONES",
}


def tokenize(text):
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


def parse_decimal(path):
    sec = tokenize(Path(path).read_text())
    if not ("VER" in sec and "OBJSENSE" in sec and "VAR" in sec):
        raise ValueError("missing VER/OBJSENSE/VAR")
    sense = sec["OBJSENSE"][0]
    n, var_blocks = read_blocks(sec, "VAR")
    m, con_blocks = read_blocks(sec, "CON") if "CON" in sec else (0, [])
    obj = [ZERO] * n
    ow = sec.get("OBJACOORD", [])
    p = 1
    # セクション省略時は range(0) (iterable を 0 にすると TypeError:
    # 'int' object is not iterable — 生产パーサの zero 初期化と揃える)。
    for _ in (range(int(ow[0])) if ow else range(0)):
        obj[int(ow[p])] += Decimal(ow[p + 1])
        p += 2
    # OBJBCOORD は他セクションと異なり count 無しの単一スカラー値
    # (`otspot-io/src/cbf/parser.rs` および `cbflib.py` と同一規約)。
    objb_sec = sec.get("OBJBCOORD")
    if objb_sec:
        if len(objb_sec) != 1:
            raise ValueError("OBJBCOORD takes exactly one scalar value")
        obj_b = Decimal(objb_sec[0])
    else:
        obj_b = ZERO
    a = [[] for _ in range(m)]
    aw = sec.get("ACOORD", [])
    p = 1
    for _ in (range(int(aw[0])) if aw else range(0)):
        a[int(aw[p])].append((int(aw[p + 1]), Decimal(aw[p + 2])))
        p += 3
    b = [ZERO] * m
    bw = sec.get("BCOORD", [])
    p = 1
    for _ in (range(int(bw[0])) if bw else range(0)):
        b[int(bw[p])] += Decimal(bw[p + 1])
        p += 2
    if sense != "MIN":
        raise ValueError("OBJSENSE MAX not supported")
    if sec.get("INT"):
        raise ValueError("INT variables out of scope")
    return dict(n=n, var_blocks=var_blocks, m=m, con_blocks=con_blocks,
                obj=obj, obj_b=obj_b, a=a, b=b)


def structure_reject(doc):
    errs = []
    for k, _ in doc["var_blocks"]:
        if k not in ("L+", "F"):
            errs.append(f"VAR kind {k} unsupported")
    for k, _ in doc["con_blocks"]:
        if k not in ("L+", "L=", "Q", "QR"):
            errs.append(f"CON kind {k} unsupported")
    return errs


def var_domain(var_blocks):
    out = []
    for kind, size in var_blocks:
        out.extend([kind] * size)
    return out


def dump_file(path):
    with path.open() as handle:
        header = next(handle).strip()
        data = {}
        for line in handle:
            _, tag = line.split()
            rest = next(handle).split()
            data[tag] = [Decimal.from_float(float(v)) for v in rest]
        data.setdefault("y", [])
    return header, data


def dot(u, v):
    return sum((x * y for x, y in zip(u, v)), ZERO)


def l2(v):
    return dot(v, v).sqrt()


# ---------------------------------------------------------------------------
# 独立 audit — production-form 残差 + 診断期互換メトリク
# ---------------------------------------------------------------------------
def audit(cbf_path, dump_path):
    doc = parse_decimal(cbf_path)
    errs = structure_reject(doc)
    if errs:
        raise ValueError("structure: " + "; ".join(errs))
    n, m = doc["n"], doc["m"]
    dom = var_domain(doc["var_blocks"])
    c, a_rows, b = doc["obj"], doc["a"], doc["b"]
    _header, vals = dump_file(dump_path)
    x, s, z = vals["x"], vals["s"], vals["z"]
    y = vals["y"]
    assert len(x) == n, f"dump x len {len(x)} != n {n}"
    blocks = []
    cur = 0
    for kind, size in doc["con_blocks"]:
        blocks.append((kind, cur, cur + size))
        cur += size
    eq_rows = [i for kind, st, en in blocks if kind == "L="
               for i in range(st, en)]
    yidx = {r: k for k, r in enumerate(eq_rows)}
    assert len(y) == len(eq_rows), (
        f"dump y len {len(y)} != L= rows {len(eq_rows)}")
    f_aff = [sum((co * x[col] for col, co in a_rows[i]), ZERO) + b[i]
             for i in range(m)]
    coord = {}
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
    # ---- dump レイアウト正規化 (full / standard / dense-F 欠落: 両 dump 互換) --
    # full: 本番 full-layout writer — VAR n + CON m の全スロットで、L= 行も
    #   s/z の位置を占める。standard: 旧 dump (L= スロット欠落、n+m-#eq)。
    #   dense-F 欠落: 旧 dense 経路 (F 位置も欠落) → 復元後 primal-only へ。
    layout = "standard"
    s2, z2 = list(s), list(z)
    expected = n + m - len(eq_rows)
    eqset = set(eq_rows)
    crow = [i for i in range(m) if i not in eqset]
    f_pos = [j for j in range(n) if dom[j] == "F"]
    if eq_rows and len(s) == len(z) == n + m:
        layout = "full"
    elif len(s) == len(z) == expected:
        pass
    elif f_pos and len(s) == len(z) == expected - len(f_pos):
        layout = "dense-fomitted"
        it = iter(s)
        s2 = [next(it) if j not in f_pos else x[j] for j in range(n)] \
            + list(s[len(s) - (m - len(eq_rows)):])
        it = iter(z)
        z2 = [next(it) if j not in f_pos else ZERO for j in range(n)] \
            + list(z[len(z) - (m - len(eq_rows)):])
    want = n + m if layout == "full" else expected
    assert len(s2) == len(z2) == want, (
        f"dump s/z len {len(s)}/{len(z)} !="
        f"{' n+m (full)' if layout == 'full' else ' n+m-#eq'} {want}")
    slot = {}
    for k, i in enumerate(crow):
        # full では eq 行もスロット位置を占めるので位置 = ファイル行番号。
        slot[i] = n + (i if layout == "full" else k)
    # ---- 原始残差 (本番 pres の分割: 等式 ry と円錐 rz) ----
    r_con = [s2[k] - x[k] for k in range(n)]
    for i in crow:
        r_con.append(s2[slot[i]] - coord[i])
    r_eq = [f_aff[r] for r in eq_rows]
    norm_h_con = l2([b[i] for i in crow])   # var 行の h=0 は寄与なし;
    # QR ブロックの回転は対の l2 を保存するので回転前の b から計算して可。
    norm_b_eq = l2([b[i] for i in eq_rows])
    rp = r_con + r_eq                       # 診断期合成残差 (互換用)
    # ---- dual rd = c + A^T y + G^T z ----
    rd = list(c)
    for jj in range(n):
        if dom[jj] == "L+":
            rd[jj] -= z2[jj]
    for kind, st, en in blocks:
        if kind in ("L+", "Q"):
            for i in range(st, en):
                zi = z2[slot[i]]
                for col, co in a_rows[i]:
                    rd[col] -= co * zi
        elif kind == "L=":
            for i in range(st, en):
                yi = y[yidx[i]]
                for col, co in a_rows[i]:
                    rd[col] += co * yi
        elif kind == "QR":
            zu, zv = z2[slot[st]], z2[slot[st + 1]]
            for col, co in a_rows[st]:
                rd[col] -= co * (zu + zv) / SQRT2
            for col, co in a_rows[st + 1]:
                rd[col] -= co * (zu - zv) / SQRT2
            for k in range(st + 2, en):
                for col, co in a_rows[k]:
                    rd[col] -= co * z2[slot[k]]
    # ---- 円錐所属マージン (dump s/z) ----
    def orth_min(v):
        ok = [v[j] for j in range(n) if dom[j] == "L+"]
        return min(ok) if ok else BIG
    s_orth, z_orth = orth_min(s2), orth_min(z2)
    z_free_max = max([abs(z2[j]) for j in range(n) if dom[j] == "F"],
                     default=ZERO)
    s_eq_max = ZERO
    soc_margin_min = QR2 = QR2uv = ZQ2 = ZQ2uv = BIG
    # 受入ゲート用の 1 次スケール margin (acceptance_gate.md §2): h0^2-|t|^2
    # や 2uv-|t|^2 は apex 近傍で 2 次になるため eps 線形閾値と比較できない
    # (sqrt(eps) オーダーの所属違反が素通りする)。対応する 1 次量
    # h0-|t| / (u+v)-sqrt((u-v)^2+2|t|^2) を使う (det 欄は diag_replica 互換)。
    soc_s_lin_min = soc_z_lin_min = QR2lin = ZQ2lin = BIG
    s_head_min = z_head_min = BIG
    for kind, st, en in blocks:
        if kind == "L+":
            for i in range(st, en):
                s_head_min = min(s_head_min, s2[slot[i]])
                z_head_min = min(z_head_min, z2[slot[i]])
        elif kind == "L=":
            for i in range(st, en):
                s_eq_max = max(s_eq_max, abs(f_aff[i]))
        elif kind == "Q":
            h0s = s2[slot[st]]
            tw2s = sum((s2[slot[k]] * s2[slot[k]]
                        for k in range(st + 1, en)), ZERO)
            soc_margin_min = min(soc_margin_min, h0s * h0s - tw2s)
            soc_s_lin_min = min(soc_s_lin_min, h0s - tw2s.sqrt())
            s_head_min = min(s_head_min, h0s)
            h0z = z2[slot[st]]
            tw2z = sum((z2[slot[k]] * z2[slot[k]]
                        for k in range(st + 1, en)), ZERO)
            soc_margin_min = min(soc_margin_min, h0z * h0z - tw2z)
            soc_z_lin_min = min(soc_z_lin_min, h0z - tw2z.sqrt())
            z_head_min = min(z_head_min, h0z)
        elif kind == "QR":
            for v, is_s in ((s2, True), (z2, False)):
                h0, h1 = v[slot[st]], v[slot[st + 1]]
                u = (h0 + h1) / SQRT2
                vv = (h0 - h1) / SQRT2
                tw2 = sum((v[slot[k]] * v[slot[k]]
                           for k in range(st + 2, en)), ZERO)
                q = 2 * u * vv - tw2
                lin = (u + vv) - ((u - vv) * (u - vv) + 2 * tw2).sqrt()
                if is_s:
                    QR2, QR2uv = min(QR2, q), min(QR2uv, u, vv)
                    QR2lin = min(QR2lin, lin)
                else:
                    ZQ2, ZQ2uv = min(ZQ2, q), min(ZQ2uv, u, vv)
                    ZQ2lin = min(ZQ2lin, lin)
    # ---- x 由来スラック (primal-only ゲート用; dump s 非依存) ----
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
                c_soc_margin = min(c_soc_margin, cv[0]
                                   - (sum(v * v for v in cv[1:])) ** 0.5)
                c_soc_head = min(c_soc_head, cv[0])
        elif kind == "QR":
            # coord[st..en] は標準 SOC 座標へ変換済みのため、回転円錐所属マージンは
            # 変換前の元座標 f_aff[st..en] = (u, v, tail) 上で評価する。
            u, vv = float(f_aff[st]), float(f_aff[st + 1])
            tw2 = sum(float(f_aff[i]) ** 2 for i in range(st + 2, en))
            c_qr_margin = min(c_qr_margin,
                              (u + vv) - ((u - vv) ** 2 + 2 * tw2) ** 0.5)
            c_qr_uv = min(c_qr_uv, u, vv)
    # ---- 目的値・恒等式・production 型残差/gap ----
    sz = dot(s2, z2)
    cx = dot(c, x)
    pobj = cx + doc["obj_b"]
    # OBJBCOORD 定数は目的関数そのものなので dual 側にも同じ定数が入る。
    # 欠落させると G7 (pobj - dobj - s.z = 0) が OBJBCOORD ≠ 0 の正当解で
    # 成立せず誤 fail になる。
    dobj = doc["obj_b"]
    for kind, st, en in blocks:
        if kind in ("L+", "Q"):
            for i in range(st, en):
                dobj -= b[i] * z2[slot[i]]
        elif kind == "L=":
            for i in range(st, en):
                dobj += b[i] * y[yidx[i]]
        elif kind == "QR":
            hu = (b[st] + b[st + 1]) / SQRT2
            hv = (b[st] - b[st + 1]) / SQRT2
            dobj -= hu * z2[slot[st]] + hv * z2[slot[st + 1]]
            for k in range(st + 2, en):
                dobj -= b[k] * z2[slot[k]]
    z_cone = ([z2[j] for j in range(n) if dom[j] == "L+"]
              + [z2[slot[i]] for i in crow])
    eq_slot_s_max = ZERO
    eq_slot_z_err = ZERO
    if layout == "full":
        for i in eq_rows:
            eq_slot_s_max = max(eq_slot_s_max, abs(s2[n + i]))
            yi = y[yidx[i]]
            eq_slot_z_err = max(
                eq_slot_z_err,
                abs(z2[n + i] + yi) / (ONE + abs(yi)),
            )
    # 診断期との突合用に s_head/z_head を分離したが、診断期 verify_all は
    # s/z 共通 min に集約していた — 互換欄として s_soc_head_min は両者の
    # min を入れる (diag_replica が診断期と同じ集合で判定するため)。
    return {
        "pres": float(max(l2(r_eq) / (ONE + norm_b_eq),
                          l2(r_con) / (ONE + norm_h_con))),
        "dres": float(l2(rd) / (ONE + l2(c))),
        "gap": float(sz / (ONE + abs(cx))),
        "norm_h_con": float(norm_h_con), "norm_b_eq": float(norm_b_eq),
        "norm_c": float(l2(c)), "z_norm": float(l2(z2)),
        "cone_scale_s": 1.0 + float(norm_h_con),
        "cone_scale_z": max(1.0, float(l2(z_cone))),
        "cone_s_min": float(min(s_orth, QR2lin, QR2uv, soc_s_lin_min,
                                s_head_min)),
        "cone_z_min": float(min(z_orth, ZQ2lin, ZQ2uv, soc_z_lin_min,
                                z_head_min)),
        "eq_slot_s_maxabs": float(eq_slot_s_max),
        "eq_slot_z_err_max": float(eq_slot_z_err),
        # 診断期 verify_* 互換欄
        "rp_inf": float(max((abs(r) for r in rp), default=0.0)),
        "rp_rel_l2": float(l2(rp) / (ONE + l2(b))),
        "rd_inf": float(max((abs(r) for r in rd), default=0.0)),
        "rd_rel_l2": float(l2(rd) / (ONE + l2(c))),
        "s_orth_min": float(s_orth), "s_qr_margin_min": float(QR2),
        "s_qr_uv_min": float(QR2uv),
        "z_orth_min": float(z_orth), "z_qr_margin_min": float(ZQ2),
        "z_qr_uv_min": float(ZQ2uv),
        "s_soc_margin_min": float(soc_margin_min),
        "s_soc_head_min": float(min(s_head_min, z_head_min)),
        "s_eq_maxabs": float(s_eq_max), "z_free_maxabs": float(z_free_max),
        "x_min_Lplus": cx_min, "coord_soc_margin_min": c_soc_margin,
        "coord_soc_head_min": c_soc_head,
        "coord_qr_margin_min": c_qr_margin, "coord_qr_uv_min": c_qr_uv,
        "dump_layout": layout, "obj_b": float(doc["obj_b"]),
        "sz": float(sz), "pobj": float(pobj), "dobj": float(dobj),
        "sz_identity": float(pobj - dobj - sz),
    }


# ---------------------------------------------------------------------------
# ゲート関数 (受入 tier) — 診断 tier は diag_replica 側で再現・参考専用
# ---------------------------------------------------------------------------
def acceptance_gates(a, eps):
    """受入ゲート (standard layout)。超過理由 list と閾値比 dict を返す。
    境界は <= 閾値で合格。ipm.rs の strict "<" と unscale/f64 drift の余裕
    は ACCEPTANCE_MULT が吸収 (acceptance_gate.md §3)。"""
    thr = ACCEPTANCE_MULT * eps
    cone_s_thr = -CONE_MARGIN_MULT * eps * a["cone_scale_s"]
    cone_z_thr = -CONE_MARGIN_MULT * eps * a["cone_scale_z"]
    reasons = []
    ratios = {
        "pres_ratio": a["pres"] / thr,
        "dres_ratio": a["dres"] / thr,
        "gap_ratio": abs(a["gap"]) / thr,
        "cone_s_ratio": max(0.0, -a["cone_s_min"]) / abs(cone_s_thr),
        "cone_z_ratio": max(0.0, -a["cone_z_min"]) / abs(cone_z_thr),
    }
    if not (a["pres"] <= thr):
        reasons.append(f"pres={a['pres']:.3e}> {thr:.3e}")
    if not (a["dres"] <= thr):
        reasons.append(f"dres={a['dres']:.3e}> {thr:.3e}")
    if not (abs(a["gap"]) <= thr):
        reasons.append(f"gap={a['gap']:.3e}> {thr:.3e}")
    if not (a["cone_s_min"] >= cone_s_thr):
        reasons.append(f"cone_s={a['cone_s_min']:.3e}< {cone_s_thr:.3e}")
    if not (a["cone_z_min"] >= cone_z_thr):
        reasons.append(f"cone_z={a['cone_z_min']:.3e}< {cone_z_thr:.3e}")
    if not (a["s_eq_maxabs"] <= thr):
        reasons.append(f"eq_res={a['s_eq_maxabs']:.3e}> {thr:.3e}")
    if not (a["eq_slot_s_maxabs"] <= thr):
        reasons.append(f"eq_slot_s={a['eq_slot_s_maxabs']:.3e}> {thr:.3e}")
    if not (a["eq_slot_z_err_max"] <= thr):
        reasons.append(f"eq_slot_z={a['eq_slot_z_err_max']:.3e}> {thr:.3e}")
    if not (a["z_free_maxabs"] <= thr):
        reasons.append(f"z_free={a['z_free_maxabs']:.3e}> {thr:.3e}")
    # 検証器自己整合: pobj - dobj - s.z = 0 は定義恒等式 (独立演算の
    # 自己診断)。超えれば dump/パーサ不一致 — 解の不合格として扱う。
    id_thr = ACCEPTANCE_MULT * eps * (1.0 + abs(a["pobj"]))
    ratios["identity_ratio"] = abs(a["sz_identity"]) / id_thr
    if not (abs(a["sz_identity"]) <= id_thr):
        reasons.append(f"identity={a['sz_identity']:.3e}> {id_thr:.3e}")
    return reasons, ratios


def acceptance_gates_primal(a, eps):
    """primal-only レイアウト (dense F 欠落 dump) の原始側受入ゲート。"""
    thr = ACCEPTANCE_MULT * eps
    cone = min(a["x_min_Lplus"], a["coord_soc_margin_min"],
               a["coord_soc_head_min"], a["coord_qr_margin_min"],
               a["coord_qr_uv_min"])
    reasons = []
    if not (a["s_eq_maxabs"] <= thr):
        reasons.append(f"eq_res={a['s_eq_maxabs']:.3e}> {thr:.3e}")
    if not (cone >= -thr):
        reasons.append(f"coord_cone_min={cone:.3e}< {-thr:.3e}")
    return reasons


def diag_replica(a, eps, obj, strict):
    """診断期検証器 (verify_all/verify_generic) の tier 判定を再現する。
    受入判定には**使わない** — 診断/受入ゲート差分の提示専用。"""
    if strict:
        g_inf, g_rel, g_margin = 1e-5, 1e-6, -1e-8
        obj_gate = 1e-6 * (1 + abs(a["pobj"]))
        sz_gate = 1e-6 * (1 + abs(a["pobj"]))
    else:
        t2 = max(1e-8, 20.0 * eps)
        g_inf, g_rel, g_margin = 100 * t2, t2, -100 * t2
        obj_gate = 100 * eps * (1 + abs(a["pobj"]))
        sz_gate = 10 * eps * (1 + abs(a["pobj"]))
    cone_min = min(a["s_orth_min"], a["z_orth_min"], a["s_qr_margin_min"],
                   a["s_qr_uv_min"], a["z_qr_margin_min"], a["z_qr_uv_min"],
                   a["s_soc_margin_min"], a["s_soc_head_min"])
    return bool(
        a["rp_inf"] <= g_inf and a["rd_inf"] <= g_inf
        and a["rp_rel_l2"] <= g_rel and a["rd_rel_l2"] <= g_rel
        and cone_min >= g_margin
        and a["s_eq_maxabs"] <= g_inf and a["z_free_maxabs"] <= g_inf
        and obj is not None and math.isfinite(obj)
        and abs(a["pobj"] - obj) <= OBJ_REPORT_TOL * (1 + abs(a["pobj"]))
        and abs(a["sz_identity"]) <= obj_gate
        and abs(a["sz"]) <= sz_gate)


def verdict_of(a, eps, status, obj, oracle, primal_only):
    rec = {}
    if status != "Optimal":
        rec["verdict"] = "not-applicable"
        return rec
    if primal_only:
        reasons = list(acceptance_gates_primal(a, eps))
        rec["gate_mode"] = "primal-only(dump-layout-gap)"
    else:
        reasons, ratios = acceptance_gates(a, eps)
        rec["acceptance_ratios"] = ratios
        rec["gate_mode"] = "full"
    if obj is None:
        reasons.append("solver-obj-missing")
    elif not (isinstance(obj, (int, float)) and math.isfinite(obj)):
        reasons.append(f"solver-obj-nonfinite={obj}")
    elif not (
        math.isfinite(a["pobj"])
        and abs(a["pobj"] - obj) <= OBJ_REPORT_TOL * (1 + abs(a["pobj"]))
    ):
        reasons.append(f"obj_report pobj={a['pobj']:.6e} vs {obj:.6e}")
    if reasons:
        rec["verdict"] = "fail"
        rec["fail_reasons"] = reasons
        return rec
    if oracle is None or oracle[1] != "optimal":
        rec["verdict"] = "oracle_missing"
        if oracle is not None:
            rec["clarabel_status"] = oracle[1]
        return rec
    oval = oracle[0]
    if not (isinstance(oval, (int, float)) and math.isfinite(oval)):
        rec["verdict"] = "oracle_missing"
        rec["clarabel_status"] = "nonfinite-oracle-obj"
        return rec
    rec["clarabel_obj"] = oval
    rec["clarabel_status"] = "optimal"
    orel = abs(a["pobj"] - oval) / (1 + abs(oval))
    rec["oracle_rel"] = orel
    if not (math.isfinite(orel) and orel <= ORACLE_REL_TOL):
        rec["verdict"] = "fail"
        rec["fail_reasons"] = [f"oracle_rel={orel:.3e}> "
                               f"{ORACLE_REL_TOL:.0e}"]
    else:
        rec["verdict"] = "primal_only" if primal_only else "full_kkt"
    return rec


# ---------------------------------------------------------------------------
# オラクル (Clarabel, cbflib 経由) とそのキャッシュ
# ---------------------------------------------------------------------------
oracle_cache_fail = set()


def oracle_obj(cbf_path):
    import importlib.util
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location(
        "cbflib_l6", here / "cbflib.py")
    cbflib = importlib.util.module_from_spec(spec)
    sys.modules["cbflib_l6"] = cbflib
    spec.loader.exec_module(cbflib)
    doc = cbflib.parse_cbf_text(Path(cbf_path).read_text())
    _x, prob = cbflib.cbf2cvxpy(doc)
    import cvxpy as cp
    prob.solve(solver=cp.CLARABEL)
    return float(prob.value), str(prob.status)


def load_oracle_cache(paths):
    cache = {}
    for p in paths:
        for line in Path(p).read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "cbf" in r and r.get("clarabel_status") == "optimal":
                oval = r.get("clarabel_obj")
                if isinstance(oval, (int, float)) and math.isfinite(oval):
                    cache.setdefault(r["cbf"], (oval, "optimal"))
                else:
                    cache.setdefault(r["cbf"], (None, "nonfinite-oracle-obj"))
    return cache


def family_of(cbf):
    stem = Path(cbf).name
    stem = re.sub(r"\.cbf$", "", stem)
    return re.sub(r"_s\d+_b\d+$", "", stem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="?", type=Path)
    ap.add_argument("out", nargs="?", type=Path)
    ap.add_argument("--map", type=Path)
    ap.add_argument("--oracle-cache", action="append", default=[])
    ap.add_argument("--no-oracle", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not (args.runs and args.out and args.map):
        ap.error("RUNS_DIR OUT_JSONL --map MAP_JSON required")
    mapping = json.loads(args.map.read_text())
    cache = {} if args.no_oracle else load_oracle_cache(args.oracle_cache)
    records = []
    for d in sorted(p for p in args.runs.iterdir() if p.is_dir()):
        so = d / "stdout.csv"
        if not so.exists():
            continue
        lines = [ln for ln in so.read_text().strip().splitlines()
                 if not ln.startswith("problem,") and ln.strip()]
        st, obj, iters = ("NoRun", None, None)
        if lines:
            row = lines[-1].split(",")
            st = row[1] if len(row) > 1 else "NoRun"
            obj = float(row[2]) if len(row) > 2 and row[2] else None
            iters = int(row[3]) if len(row) > 3 and row[3] else None
        m = mapping.get(d.name)
        rec = {"run": d.name, "status": st, "obj": obj, "iters": iters}
        if m is None:
            rec["error"] = "not-in-map"
            records.append(rec)
            continue
        cbf, eps = m["cbf"], float(m.get("eps", 1e-6))
        rec["cbf"] = cbf
        rec["eps"] = eps
        rec["family"] = family_of(cbf)
        mc = re.search(r"_(E\d\d)$", d.name)
        rec["cond"] = mc.group(1) if mc else "default"
        dump_p = d / "dump.txt.unscaled"
        if not dump_p.exists():
            rec["verdict"] = "not-applicable"
            rec["error"] = "no-dump"
            records.append(rec)
            continue
        try:
            a = audit(cbf, dump_p)
            rec.update(a)
            primal_only = a["dump_layout"] == "dense-fomitted"
            oracle = None
            if st == "Optimal" and not args.no_oracle:
                if cbf not in cache and cbf not in oracle_cache_fail:
                    try:
                        cache[cbf] = oracle_obj(cbf)
                    except Exception as e:  # noqa: BLE001
                        oracle_cache_fail.add(cbf)
                        cache[cbf] = (None, f"error:{type(e).__name__}")
                oracle = cache.get(cbf)
            rec.update(verdict_of(a, eps, st, obj, oracle, primal_only))
            rec["diag_verified_eps_replica"] = diag_replica(a, eps, obj,
                                                             strict=False)
            rec["diag_verified_strict_replica"] = diag_replica(a, eps, obj,
                                                               strict=True)
        except Exception as e:  # noqa: BLE001 — 記録し黙殺しない
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["verdict"] = "fail" if st == "Optimal" else "not-applicable"
            rec["fail_reasons"] = [f"verifier-error {rec['error']}"]
        records.append(rec)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    from collections import Counter
    c = Counter(r.get("verdict", "error") for r in records)
    n_opt = sum(1 for r in records if r["status"] == "Optimal")
    print(f"runs={len(records)} optimal={n_opt} "
          + " ".join(f"{k}={v}" for k, v in sorted(c.items())))
    return 0


# ---------------------------------------------------------------------------
# 自己テスト sentinel (期待判定と 1 件でも異えば exit 1)
# ---------------------------------------------------------------------------
P1_CBF = (
    "VER 1\nOBJSENSE MIN\nVAR 2 1 L+ 2\nCON 1 1 L+ 1\n"
    "OBJACOORD 1 0 -1.0\n"
    "ACOORD 1 0 0 -1.0\n"
    "BCOORD 1 0 3.0\n")
# min -x0 s.t. -x0+3 >= 0, x0,x1 >= 0。exact KKT: x=(3,0), s=(3,0|0),
# z=(0,0|1), obj=-3, rp=rd=sz=0 (すべて有理数で厳密)。
P3_CBF = (
    "VER 1\nOBJSENSE MIN\nVAR 3 2 L+ 2 F 1\nCON 1 1 L+ 1\n"
    "OBJACOORD 1 0 -1.0\n"
    "ACOORD 1 0 0 -1.0\n"
    "BCOORD 1 0 3.0\n")
# 同上 + 未接続 F 変数 x2 (目的・制約非出現)。dense 経路 dump は F 位置の
# s/z エントリを落とす (E-3 実測レイアウト)。
# min x0 s.t. x0-1=0 (L=)。exact KKT: x=(1), y=(-1)、full-layout dump は
# s = (x0 | s_eq) = (1,0), z = (z_F | -y) = (0,1) — eq スロットを含む (#153 審査)。
P4_CBF = (
    "VER 1\nOBJSENSE MIN\nVAR 1 1 F 1\nCON 1 1 L= 1\n"
    "OBJACOORD 1 0 1.0\n"
    "ACOORD 1 0 0 1.0\n"
    "BCOORD 1 0 -1.0\n")
# P1 + OBJBCOORD 2.0 (単一スカラー規約)。G7 恒等式は pobj/dobj 双方に同一定数が必要。
P5_CBF = P1_CBF + "OBJBCOORD 2.0\n"
# 目的ゼロ・定数ゼロの Q 2 円錐のみ (OBJACOORD/ACOORD/BCOORD は count 0)。
# dump z の tail 違反は det 値が 2 次になるため det 閾値では素通りした。
P6_CBF = (
    "VER 1\nOBJSENSE MIN\nVAR 1 1 F 1\nCON 2 1 Q 2\n"
    "OBJACOORD 0\nACOORD 0\nBCOORD 0\n")
# P6 から 3 セクションを完全に省略した版 (生産パーサの zero 初期化経路)。
P7_CBF = "VER 1\nOBJSENSE MIN\nVAR 1 1 F 1\nCON 2 1 Q 2\n"
# 大 RHS (1e6) の Q 2 円錐: primal scale 1e6 で dual z 違反 (1e-3) が隠されないこと。
P8_CBF = (
    "VER 1\nOBJSENSE MIN\nVAR 1 1 F 1\nCON 2 1 Q 2\n"
    "BCOORD 1 0 1000000.0\n")
# 定数 QR 3 ブロック (1, 1, 1) + 未接続 F 変数: 旧 F 省略ダンプの primal-only で
# 既に標準 SOC 座標へ変換済みの coord を二重回転せず正当解を通すこと。
P9_CBF = (
    "VER 1\nOBJSENSE MIN\nVAR 1 1 F 1\nCON 3 1 QR 3\n"
    "BCOORD 3 0 1.0 1 1.0 2 1.0\n")


# L= (y=-1e6) と Q 2 円錐を併設: full-layout の大きい z_eq=1e6 が cone_scale_z を
# 水増しせず、無効な Q dual (0, 1e-3) が cone_z で fail すること。
P10_CBF = (
    "VER 1\nOBJSENSE MIN\nVAR 1 1 F 1\nCON 3 2 L= 1 Q 2\n"
    "OBJACOORD 1 0 1000000.0\n"
    "ACOORD 1 0 0 1.0\n"
    "BCOORD 1 0 -1.0\n")


def _dump_lines(x, y, z, s):
    def arr(v):
        return " ".join(repr(float(v)) for v in v)
    return "\n".join([
        f"# acceptance-selftest nx={len(x)}",
        "@@ x", arr(x), "@@ y", arr(y), "@@ z", arr(z), "@@ s", arr(s)])


def selftest():
    eps = 1e-6
    fails = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cbf1 = tmp / "p1.cbf"
        cbf1.write_text(P1_CBF)
        cbf3 = tmp / "p3.cbf"
        cbf3.write_text(P3_CBF)
        cbf4 = tmp / "p4.cbf"
        cbf4.write_text(P4_CBF)
        cbf5 = tmp / "p5.cbf"
        cbf5.write_text(P5_CBF)
        cbf6 = tmp / "p6.cbf"
        cbf6.write_text(P6_CBF)
        cbf7 = tmp / "p7.cbf"
        cbf7.write_text(P7_CBF)
        cbf8 = tmp / "p8.cbf"
        cbf8.write_text(P8_CBF)
        cbf9 = tmp / "p9.cbf"
        cbf9.write_text(P9_CBF)
        cbf10 = tmp / "p10.cbf"
        cbf10.write_text(P10_CBF)
        base_x, base_y = [3.0, 0.0], []
        base_z, base_s = [0.0, 0.0, 1.0], [3.0, 0.0, 0.0]
        # オラクルキャッシュ手作り (cvxpy 無しでも自己テストが走るように)
        good_cache = tmp / "good_cache.jsonl"
        good_cache.write_text(json.dumps(
            {"cbf": str(cbf1), "clarabel_obj": -3.0,
             "clarabel_status": "optimal"}) + "\n")
        bad_cache = tmp / "bad_cache.jsonl"
        bad_cache.write_text(json.dumps(
            {"cbf": str(cbf1), "clarabel_obj": -4.0,
             "clarabel_status": "optimal"}) + "\n")
        c3_cache = tmp / "c3_cache.jsonl"
        c3_cache.write_text(json.dumps(
            {"cbf": str(cbf3), "clarabel_obj": -3.0,
             "clarabel_status": "optimal"}) + "\n")

        def one_line_cache(name, cbf, obj):
            path = tmp / f"cache_{name}.jsonl"
            path.write_text(json.dumps(
                {"cbf": str(cbf), "clarabel_obj": obj,
                 "clarabel_status": "optimal"}) + "\n")
            return str(path)

        def check(name, expect, cbf=cbf1, x=None, y=None, z=None, s=None,
                  cache=str(good_cache), obj=-3.0, no_oracle=False,
                  reason_substr=None):
            group = tmp / ("g_" + name)
            rd = group / name
            rd.mkdir(parents=True)
            dump_text = _dump_lines(
                base_x if x is None else x,
                base_y if y is None else y,
                base_z if z is None else z,
                base_s if s is None else s)
            (rd / "dump.txt.unscaled").write_text(dump_text + "\n")
            (rd / "stdout.csv").write_text(
                "problem,status,objective,iterations,time_sec\n"
                "p,Optimal," + repr(obj) + ",1,0.0\n")
            runmap = {name: {"cbf": str(cbf), "eps": eps}}
            (tmp / f"map_{name}.json").write_text(json.dumps(runmap))
            cmd = [sys.executable, str(Path(__file__).resolve()), str(group),
                   str(tmp / f"out_{name}.jsonl"),
                   "--map", str(tmp / f"map_{name}.json")]
            if no_oracle:
                cmd.append("--no-oracle")
            else:
                cmd += ["--oracle-cache", cache]
            r = subprocess.run(cmd, capture_output=True, text=True)
            try:
                rec = json.loads(
                    (tmp / f"out_{name}.jsonl").read_text().strip())
            except Exception as e:  # noqa: BLE001
                fails.append(f"{name}: no record ({e}) "
                             f"stderr={r.stderr[:300]}")
                return
            got = rec.get("verdict")
            if got != expect:
                fails.append(f"{name}: verdict={got} expect={expect} "
                             f"reasons={rec.get('fail_reasons')}")
            elif reason_substr is not None:
                rs = " | ".join(rec.get("fail_reasons", []))
                if reason_substr not in rs or "verifier-error" in rs:
                    fails.append(f"{name}: reason {reason_substr!r} "
                                 f"absent from {rs!r}")

        # 正例 (exact KKT + オラクル一致) → full_kkt
        check("t_pos", "full_kkt")
        # オラクル欠損 → oracle_missing (KKT 全合格でも合格集計しない)
        check("t_oracleless", "oracle_missing", no_oracle=True)
        # オラクル不一致 → fail
        check("t_oraclebad", "fail", cache=str(bad_cache),
              reason_substr="oracle_rel")
        # 閾値内侧 (残差 ~1e-7 ≤ 2·eps) → full_kkt
        check("t_under", "full_kkt", x=[3.0, 1e-7], s=[3.0000001, 1e-7, 0.0])
        # pres 違反: x0=3.001 (s=x 維持) → 円錐行残差 1e-3/4 ≫ 2e-6
        check("t_pres", "fail", x=[3.001, 0.0], s=[3.001, 0.0, 0.0],
              reason_substr="pres=")
        # dres 違反: z_row=1.001 → rd=(1e-3)/2 ≫ 2e-6
        check("t_dres", "fail", z=[0.0, 0.0, 1.001],
              reason_substr="dres=")
        # gap 違反のみ: sz=3z0, rd=0 保持 (z_row=1+z0) → gap=3z0/(1+3)
        zg = 2.667e-6            # gap=2.0e-6·1.00013 > 2·eps
        check("t_gap", "fail", z=[zg, 0.0, 1.0 + zg],
              reason_substr="gap=")
        # 円錐違反のみ: x1=s1=-1e-3 (rp=0, rd=0, sz=0 のまま s の符号だけ負)
        check("t_cone", "fail", x=[3.0, -1e-3], s=[3.0, -1e-3, 0.0],
              reason_substr="cone_s=")
        # 閾値外側境界: gap = 2.000001·eps·(1+|cx|)/... → fail
        ze = 8e-6 / 3.0 * (1.0 + 1e-9)      # gap=2e-6·(1+1e-9) > 2e-6
        check("t_edge_out", "fail", z=[ze, 0.0, 1.0 + ze],
              reason_substr="gap=")
        # 閾値内侧境界: gap = 2e-6·(1-1e-6) → full_kkt
        zi = 8e-6 / 3.0 * (1.0 - 1e-6)
        check("t_edge_in", "full_kkt", z=[zi, 0.0, 1.0 + zi])
        # primal-only: dense-fomitted dump (F 位置 s/z 欠落) → primal_only
        check("t_primalonly", "primal_only", cbf=cbf3, cache=str(c3_cache),
              x=[3.0, 0.0, 7.0], z=[0.0, 0.0, 1.0], s=[3.0, 0.0, 0.0])
        # full-layout dump (L= スロットあり, y=-1 ≠ 0) → full_kkt。
        check("t_fulley", "full_kkt", cbf=cbf4,
              cache=one_line_cache("p4", cbf4, 1.0),
              x=[1.0], y=[-1.0], z=[0.0, 1.0], s=[1.0, 0.0], obj=1.0)
        # full-layout dump の L= スロット s_eq != 0 は fail すること。
        check("t_fulley_bad_seq", "fail", cbf=cbf4,
              cache=one_line_cache("p4_seq", cbf4, 1.0),
              x=[1.0], y=[-1.0], z=[0.0, 0.0], s=[1.0, 123.0], obj=1.0,
              reason_substr="eq_slot_s=")
        # full-layout dump の L= スロット z_eq != -y は fail すること。
        check("t_fulley_bad_zeq", "fail", cbf=cbf4,
              cache=one_line_cache("p4_zeq", cbf4, 1.0),
              x=[1.0], y=[-1.0], z=[0.0, 0.0], s=[1.0, 0.0], obj=1.0,
              reason_substr="eq_slot_z=")
        # full-layout で大きい L= 乗数 z_eq=1e6 が cone_scale_z を水増ししないこと。
        check("t_fulley_zeq_no_inflate", "fail", cbf=cbf10,
              cache=one_line_cache("p10", cbf10, 1e6),
              x=[1.0], y=[-1e6], z=[0.0, 1e6, 0.0, 1e-3],
              s=[1.0, 0.0, 0.0, 0.0], obj=1e6, reason_substr="cone_z=")
        # OBJBCOORD ≠ 0 (単一スカラー): G7 恒等式の両辺に定数。
        check("t_objb", "full_kkt", cbf=cbf5,
              cache=one_line_cache("p5", cbf5, -1.0), obj=-1.0)
        # apex 円錐違反: z tail=1e-3 は dual 側 (cone_z) で fail。
        check("t_apex", "fail", cbf=cbf6,
              cache=one_line_cache("p6", cbf6, 0.0),
              x=[0.0], z=[0.0, 0.0, 1e-3], s=[0.0, 0.0, 0.0], obj=0.0,
              reason_substr="cone_z=")
        # coord セクション省略 (count 無し) は zero 初期化として解析可能。
        check("t_omitted", "full_kkt", cbf=cbf7,
              cache=one_line_cache("p7", cbf7, 0.0),
              x=[0.0], z=[0.0, 0.0, 0.0], s=[0.0, 0.0, 0.0], obj=0.0)
        # 大 RHS (1e6) での標準 SOC dual 違反 (1e-3) が cone_z で fail すること。
        check("t_soc_dual_scale", "fail", cbf=cbf8,
              cache=one_line_cache("p8", cbf8, 0.0),
              x=[0.0], z=[0.0, 0.0, 1e-3], s=[0.0, 1e6, 0.0], obj=0.0,
              reason_substr="cone_z=")
        # 旧 F 省略ダンプの定数 QR=(1,1,1) が二重回転されず primal_only で通ること。
        check("t_qr_primalonly", "primal_only", cbf=cbf9,
              cache=one_line_cache("p9", cbf9, 0.0),
              x=[0.0], z=[0.0, 0.0, 0.0], s=[math.sqrt(2.0), 0.0, 1.0],
              obj=0.0)
        # solver 申告目的値 NaN は fail-open せず fail すること。
        check("t_nan_solver_obj", "fail", obj=float("nan"),
              reason_substr="solver-obj-nonfinite")
        # oracle 目的値 NaN は独立検証と認めず oracle_missing にすること。
        check("t_nan_oracle_obj", "oracle_missing",
              cache=one_line_cache("p1_nan", cbf1, float("nan")))
    n = 21
    print("SELFTEST:", "FAIL" if fails else "OK", f"({n} sentinels)")
    for f in fails:
        print("  FAIL:", f)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
