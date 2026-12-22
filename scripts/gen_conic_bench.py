#!/usr/bin/env python3
"""gen_conic_bench.py — SOCP / 凸QCQP ベンチ生成器 + 独立オラクル manifest (issue 132)。

gen_diffprop_bench.py の流儀 (flat なインスタンスファイル + manifest.json、
参照値は独立オラクル、`--no-reference` で生成のみ) に従う。otspot の入力形式は
CBF (otspot-io cbf parser / examples/solve_cbf の読み方) に合わせ、凸二次制約は
rotated SOC (QR) で厳密表現する (epigraph 同値、数学変換の検証は
scripts/test_conic_bench.py)。

家族 (すべて連続。MISOCP は本ラウンド対象外):
* socp_ball      — k 個の第二秩序円錐 ||A_i x + b_i||_2 <= d_i·x + e_i (band
  sparse A、affine RHS head) + x >= 0、min c·x (c >= 0)。
* socp_portfolio — 密ファクタ F の ellipsoidal リスク ||F x||_2 <= t、simplex
  (Σx = 1)、リターン下限 μ·x >= ρ、0 <= x <= ub、min t。
* qcqp_ball      — k 個の凸二次制約 ||L_i x + m_i||^2 <= r_i を QR 円錐で
  表現 (u = r_i 定数 head、v = 0.5) + x >= 0、min c·x (c >= 0)。
* qcqp_portfolio — リスク最小化 min ||L x||^2 (L は密ファクタ + 単位行、
  epigraph 変数 s で QR 表現)、simplex + μ·x >= ρ + 0 <= x <= ub。

feasible-by-construction: 内部点 x0 を先に描き、RHS/閾値を x0 の余白付きで
設定する (--verify が cvxpy 残差で内部点を実測検証。既定 ON)。
参照値 = 書き出した CBF を cbflib で再パース → cvxpy/CLARABEL で解いた目的値
(生成器の意図ではなく「実ファイル」に対するオラクル)。CROSSCHECK 許容差は
manifest の crosscheck フィールドに開示 (既定 rel 1e-4 / abs 1e-7)。

Usage:
    python3 scripts/gen_conic_bench.py --out data/conic_bench \
        --scales 1000,10000,100000 --seeds 1,2
    # 10^6 smoke は明示的に: --scales 1000000 --families socp_portfolio
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cbflib import CbfDoc, emit_cbf, parse_cbf_text, check_cbf_structure  # noqa: E402

# 円錐 tail の bandwidth (band-sparse 家系の 1 行あたり nnz)。実 cblib 問題の
# 行が疎であることに対応させるための値 (根拠: 密だと portfolio 家と区別が
# つかず、疎すぎると行間結合が弱くなりすぎる中間帯を踏めない)。
BAND_NNZ = 5
# band 系 tail 次元。Q/QR 円錐の次元が 1 に退化すると LP と同じ仕事量に
# なって計測対象がズレるため、2 桁固定で確保する。
CONE_TAIL_DIM = 25
# 規模パラメータ n のクリップ域 (予算公式 n = budget/60 が生む細長さを抑える)。
N_MIN, N_MAX = 30, 4000
# L= 残差の許容 (x0 構成が 1/n 和などの浮動小数で厳密 0 にならないための下限
# 妥当な閾値; 問題係数の桁 ~1 なので 1e-9 は実質「厳密成立」の判定誤差)。
EQ_RESID_TOL = 1e-9


def family_rng(seed: int, budget: int, family: str) -> random.Random:
    """家族単位の RNG をプロセス横断で決定論的に導出する。

    旧実装 `hash((seed, budget, family)) & 0xFFFFFFFF` は tuple に str を
    含むため str hash の PYTHONHASHSEED によるプロセス毎ランダム化をそのまま
    受け、同一 CLI seed でも生成インスタンスが再現不能だった (ベンチ比較・
    失敗再現の前提が壊れる)。blake2b 8-byte ダイジェスト (64-bit) → int は
    プロセス横断で安定。回帰テスト: test_conic_bench.
    test_seed_determinism_across_processes。
    """
    digest = hashlib.blake2b(f"{seed}|{budget}|{family}".encode(),
                             digest_size=8).digest()
    return random.Random(int.from_bytes(digest, "big"))


def band_rows(rng: random.Random, d: int, n: int):
    """d×n の band-sparse 行リスト {col: coeff}。帯の開始は行ごとに
    rng で完全ランダム: 開始を floor(i*n/d) の格子にすると全ブロックで
    同一の被覆集合になり、n が帯総幅 (d*BAND_NNZ) を超えた列がどの
    制約にも現れない (負目的係数と組み合わさり問題が真に非有界化する —
    初回実測で qcqp_ball b10^4 以上が oracle_unbounded、b10^3 が
    通路可という形で表面化した)。ランダム開始なら被覆の穴は
    (1-5/n)^(dk) で指数的に消える。"""
    rows = []
    for _ in range(d):
        start = rng.randrange(n)
        cols = {}
        for k in range(BAND_NNZ):
            c = (start + k) % n
            cols[c] = float(rng.randint(-4, 4)) or 1.0
        rows.append(cols)
    return rows


def gen_socp_ball(budget: int, seed: int) -> tuple[CbfDoc, dict]:
    """||A_i x + b_i|| <= d_i·x + e_i (Q)、x >= 0、min c·x。"""
    rng = family_rng(seed, budget, "socp_ball")
    n = max(N_MIN, min(N_MAX, budget // 60))
    k = max(2, budget // (n + CONE_TAIL_DIM * BAND_NNZ))
    d = CONE_TAIL_DIM
    x0 = [rng.uniform(0.5, 1.5) for _ in range(n)]
    c = [rng.uniform(0.2, 1.0) for _ in range(n)]
    a_coord: dict[tuple[int, int], float] = {}
    b_coord: dict[int, float] = {}
    con_blocks = []
    row = 0
    for _ in range(k):
        tail = band_rows(rng, d, n)
        # head: t(x) = d_i·x + e_i >= ||A x + b||。d_i >= 0 係数、e_i は
        # x0 での過剰余白 (slack) 付きで構成 → x0 が厳密内部点。
        head_cols = {j: rng.uniform(0.1, 0.5) for j in range(n)}
        a_vec = []
        b_vec = []
        for ti, cols in enumerate(tail):
            av = sum(cols.get(j, 0.0) * x0[j] for j in range(n))
            bv = rng.uniform(-1.0, 1.0)
            a_vec.append(av)
            b_vec.append(bv)
            for col_j, val in cols.items():
                a_coord[(row + 1 + ti, col_j)] = val
            b_coord[row + 1 + ti] = bv
        norm0 = math.sqrt(sum((av + bv) ** 2 for av, bv in zip(a_vec, b_vec)))
        slack = rng.uniform(0.5, 2.0)
        e = norm0 + slack - sum(head_cols[j] * x0[j] for j in range(n))
        for col_j, val in head_cols.items():
            a_coord[(row, col_j)] = val
        b_coord[row] = e
        con_blocks.append(("Q", d + 1))
        row += d + 1
    doc = CbfDoc(n=n, var_blocks=[("L+", n)], m=row, con_blocks=con_blocks,
                 obj_a={j: c[j] for j in range(n) if c[j] != 0.0},
                 a_coord=a_coord, b_coord=b_coord)
    return doc, {"x0": x0}


def gen_socp_portfolio(budget: int, seed: int) -> tuple[CbfDoc, dict]:
    """||F x|| <= t、Σx = 1、μ·x >= ρ、x <= ub、min t (t は自由 head 変数)。"""
    rng = family_rng(seed, budget, "socp_portfolio")
    n = max(N_MIN, min(N_MAX, budget // 50))
    # 単位行 n nnz を差し引いた残りをファクタに配分。
    k = max(2, (budget - 6 * n) // n)
    t = n  # 自由リスク変数
    mu = [rng.uniform(0.05, 1.0) for _ in range(n)]
    x0 = [1.0 / n] * n
    rho = 0.9 * sum(m * v for m, v in zip(mu, x0))
    ub = 0.5
    a_coord: dict[tuple[int, int], float] = {}
    b_coord: dict[int, float] = {}
    # L= : Σx = 1  (a·x + b == 0 → b = -1)
    for j in range(n):
        a_coord[(0, j)] = 1.0
    b_coord[0] = -1.0
    # L+ : μ·x - ρ >= 0
    for j in range(n):
        a_coord[(1, j)] = mu[j]
    b_coord[1] = -rho
    # L+ : ub - x_j >= 0 (1 変数ずつ n 行)
    for j in range(n):
        a_coord[(2 + j, j)] = -1.0
        b_coord[2 + j] = ub
    # Q : head = t (自由)、tail = (F x)_i + 単位行 x_j。単位行を入れる
    # 理由: n > k の密ファクタだけだと null space が simplex と交わり
    # t* = 0 に退化する (初回実測で oracle = -0.0 確認)。単位行により
    # t >= ||x|| >= 1/sqrt(n) > 0 が強制され、ファクタがその下限を押し上げる
    # 非自明な optimum になる (qcqp_portfolio と同一の設計判断)。
    q0 = 2 + n
    for i in range(k):
        for j in range(n):
            a_coord[(q0 + 1 + i, j)] = float(rng.randint(-4, 4)) or 1.0
    for j in range(n):
        a_coord[(q0 + 1 + k + j, j)] = 1.0
    a_coord[(q0, t)] = 1.0
    con_blocks = [("L=", 1), ("L+", 1 + n), ("Q", k + n + 1)]
    doc = CbfDoc(n=n + 1, var_blocks=[("L+", n), ("F", 1)],
                 m=q0 + k + n + 1, con_blocks=con_blocks,
                 obj_a={t: 1.0}, a_coord=a_coord, b_coord=b_coord)
    return doc, {"x0": x0 + [
        # t の内部点を ||F x0|| + 1 (厳密余白) に置く (slack=0 だと円錐
        # 境界上の点になり IPM 開始可能性の検証が偽失敗する)。
        1.0 + math.sqrt(sum(
            sum(a_coord.get((q0 + 1 + i, j), 0.0) * x0[j] for j in range(n)) ** 2
            for i in range(k + n)))]}


def _qcqp_block(rng: random.Random, rows: list[dict], m_vec: list[float],
                r_i: float, row: int, a_coord, b_coord):
    """||Lx + m||^2 <= r を QR (u=r 定数、v=0.5、w=Lx+m) で 1 ブロック化。"""
    b_coord[row] = r_i
    b_coord[row + 1] = 0.5
    for i, cols in enumerate(rows):
        for col_j, val in cols.items():
            a_coord[(row + 2 + i, col_j)] = val
        b_coord[row + 2 + i] = m_vec[i]
    return 2 + len(rows)


def gen_qcqp_ball(budget: int, seed: int) -> tuple[CbfDoc, dict]:
    """||L_i x + m_i||^2 <= r_i (QR)、x >= 0、min c·x。内部点 x0 = 0。"""
    rng = family_rng(seed, budget, "qcqp_ball")
    n = max(N_MIN, min(N_MAX, budget // 60))
    k = max(3, budget // (CONE_TAIL_DIM * BAND_NNZ))
    d = CONE_TAIL_DIM
    # c に負係数 (mostly negative) を置く: x0=0 が内部点だと c>=0 は optimum
    # を 0 角落ちに退化させ、円錐が仕事をしない計測になる。ball はスタック
    # 行数 (k*d >= n 相当) で x を有界化するので非有界化しない。
    c = [rng.uniform(-1.0, 0.3) for _ in range(n)]
    a_coord: dict[tuple[int, int], float] = {}
    b_coord: dict[int, float] = {}
    con_blocks = []
    row = 0
    for _ in range(k):
        tail = band_rows(rng, d, n)
        m_vec = [rng.uniform(-1.0, 1.0) for _ in range(d)]
        # x0 = 0 での値は ||m||^2。r をその +4 余白に → 0 が厳密内部点。
        r_i = sum(v * v for v in m_vec) + 4.0
        row += _qcqp_block(rng, tail, m_vec, r_i, row, a_coord, b_coord)
        con_blocks.append(("QR", d + 2))
    doc = CbfDoc(n=n, var_blocks=[("L+", n)], m=row, con_blocks=con_blocks,
                 obj_a={j: c[j] for j in range(n)},
                 a_coord=a_coord, b_coord=b_coord)
    return doc, {"x0": [0.0] * n}


def gen_qcqp_portfolio(budget: int, seed: int) -> tuple[CbfDoc, dict]:
    """min s、||L x||^2 <= s (QR epigraph)、Σx = 1、μ·x >= ρ、x <= ub。
    L = 密ファクタ k×n + 単位行 n (→ リスクは正定値で、epigraph が退化しない)。"""
    rng = family_rng(seed, budget, "qcqp_portfolio")
    n = max(N_MIN, min(N_MAX, budget // 60))
    k = max(2, (budget - 6 * n) // n)
    s = n  # epigraph 変数
    mu = [rng.uniform(0.05, 1.0) for j in range(n)]
    x0 = [1.0 / n] * n
    rho = 0.9 * sum(m * v for m, v in zip(mu, x0))
    ub = 0.5
    a_coord: dict[tuple[int, int], float] = {}
    b_coord: dict[int, float] = {}
    for j in range(n):
        a_coord[(0, j)] = 1.0
    b_coord[0] = -1.0
    for j in range(n):
        a_coord[(1, j)] = mu[j]
    b_coord[1] = -rho
    for j in range(n):
        a_coord[(2 + j, j)] = -1.0
        b_coord[2 + j] = ub
    qr0 = 2 + n
    # u = s、v = 0.5 (定数)。tail: ファクタ行 (密) + 単位行。
    a_coord[(qr0, s)] = 1.0
    b_coord[qr0 + 1] = 0.5
    for i in range(k):
        for j in range(n):
            a_coord[(qr0 + 2 + i, j)] = float(rng.randint(-4, 4)) or 1.0
    for j in range(n):
        a_coord[(qr0 + 2 + k + j, j)] = 1.0
    con_blocks = [("L=", 1), ("L+", 1 + n), ("QR", 2 + k + n)]
    doc = CbfDoc(n=n + 1, var_blocks=[("L+", n), ("F", 1)],
                 m=qr0 + 2 + k + n, con_blocks=con_blocks,
                 obj_a={s: 1.0}, a_coord=a_coord, b_coord=b_coord)
    risk0 = sum(sum(a_coord[(qr0 + 2 + i, j)] * x0[j] for j in range(n)) ** 2
                for i in range(k)) + sum(v * v for v in x0)
    return doc, {"x0": x0 + [risk0 + 1.0]}


FAMILIES = {
    "socp_ball": gen_socp_ball,
    "socp_portfolio": gen_socp_portfolio,
    "qcqp_ball": gen_qcqp_ball,
    "qcqp_portfolio": gen_qcqp_portfolio,
}

# オラクル worker 起動コマンド (このスクリプト自身の --oracle-worker モード)。
# テストは monkeypatch で偽 worker (sleep) に差し替えて kill 通路を検証する。
ORACLE_WORKER_CMD: list[str] = [sys.executable,
                                str(Path(__file__).resolve()),
                                "--oracle-worker"]
# オラクル kill 締切の wall グレース (--oracle-time-limit に加算)。
# 根拠: worker の solve 外固定費 = python+cvxpy import (最小問題の実測 wall
# 0.9s が下限) + CBF parse/reduction (nnz とともに増大; 10^6 smoke の
# oracle_solve_s に含まれ README-bench-infra に来歴として残す)。既定 limit
# 180s に対し 30s は import 固定費の ~30 倍で、大規模の非-solve 部を
# ハング誤判定しない範囲 (fake worker の kill 通路はテストで個別検証)。
ORACLE_PROCESS_GRACE_S = 30.0


def oracle_objective(doc: CbfDoc, time_limit_s: float, *,
                     grace_s: float | None = None):
    """書き出した CBF 相当の文書に対する独立オラクル値 (cvxpy+CLARABEL)。

    時間制約は 2 段で実行中に強制する (PR#151 P2-4 — 旧実装は solve 完了後に
    経過を比較するだけで、遅い/停止したオラクルが生成・metamorphic を無限に
    ブロックできた):
      1) solve 内: worker が CLARABEL `time_limit=` を渡す (solver 反復自体が
         limit で止まり status=user_limit → oracle_time_limit_* に写像)。
      2) wall: worker をサブプロセスで走らせ subprocess timeout=
         limit + grace_s で kill (time_limit が効かない経路 — 起動ハング・
         reduction 滞留・time_limit 無視の実装 — を oracle_external_timeout_*
         として区別可能な失敗にする。値は None、0 埋めしない)。
    返す (value, status, elapsed)。worker には disk の実ファイルと同一の
    text (emit(parse(text)) の roundtrip 安定は test_roundtrip 検証済み) を
    stdin で渡す。grace_s 省略時は ORACLE_PROCESS_GRACE_S (テスト seam)。
    VAR 側 Q/QR 円錐入力は value=None + status=ORACLE_UNSUPPORTED_VAR_CONE
    で区別可能に reject される (PR#151 N3、呼び出し側は UNVERIFIED 相当で
    失敗計上)。
    """
    grace = ORACLE_PROCESS_GRACE_S if grace_s is None else grace_s
    cmd = list(ORACLE_WORKER_CMD) + ["--oracle-time-limit", str(time_limit_s)]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, input=emit_cbf(doc), capture_output=True,
                              text=True, timeout=time_limit_s + grace)
    except subprocess.TimeoutExpired:
        return None, f"oracle_external_timeout_{time_limit_s}s", \
            time.perf_counter() - t0
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        return None, (f"oracle_worker_error_rc{proc.returncode}: "
                      f"{proc.stderr[-200:]}"), dt
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None, f"oracle_worker_bad_output: {proc.stdout[-200:]}", dt
    val = out.get("value")
    st = out.get("status", "oracle_worker_no_status")
    return (float(val) if val is not None else None), st, dt


def _oracle_worker_run(time_limit_s: float) -> int:
    """--oracle-worker モード: stdin の CBF を解き stdout に JSON 1 個。

    stdout は JSON のみ (cvxpy の warning 等は stderr — 呼び出し側が素読み
    する)。失敗は value=null + 区別可能な status で開示する (0 埋めしない)。
    VAR 側 Q/QR 円錐入力は cvxpy import ですら前に弾き
    ORACLE_UNSUPPORTED_VAR_CONE を返す (PR#151 N3 — cbf2cvxpy 側の reject
    と二重だが、worker 経路の status を区別可能に保つため)。
    time_limit は CLARABEL の solve 内予算として渡す (wall 側 kill は
    oracle_objective の subprocess timeout が担う — 2 段構え、P2-4)。
    """
    t0 = time.perf_counter()
    out = {"value": None, "status": "oracle_worker_unknown", "solve_s": 0.0}
    try:
        doc = parse_cbf_text(sys.stdin.read())
        from cbflib import has_var_side_cones
        if has_var_side_cones(doc):
            out["status"] = "ORACLE_UNSUPPORTED_VAR_CONE"
        else:
            import cvxpy as cp
            from cbflib import cbf2cvxpy
            _x, prob = cbf2cvxpy(doc)
            try:
                val = prob.solve(solver=cp.CLARABEL, time_limit=time_limit_s)
            except Exception:
                val = prob.solve(solver=cp.CLARABEL, ignore_dpp=True,
                                 verbose=False, time_limit=time_limit_s)
            if prob.status == "user_limit":
                out["status"] = f"oracle_time_limit_{time_limit_s}s"
            elif prob.status not in ("optimal", "optimal_inaccurate"):
                out["status"] = f"oracle_{prob.status}"
            else:
                out["value"] = float(val)
                out["status"] = prob.status
    except Exception as exc:  # オラクル不在は None で開示 (0 埋めしない)
        out["status"] = f"oracle_error: {type(exc).__name__}: {exc}"
    out["solve_s"] = round(time.perf_counter() - t0, 3)
    sys.stdout.write(json.dumps(out))
    return 0


def check_interior_point(doc: CbfDoc, x0: list[float]):
    """構成内部点 x0 の健全性を python 側で実測 (cvxpy 不要)。

    返す dict:
      conic_slack  L+/L-/Q/QR の最小厳密余白。>0 必須 (IPM の開始可能性)。
      domain_min   VAR 直交領域の最小値。>=0 必須 (x0=0 境界上是認 —
                   qcqp_ball は x0=0 構成だが円錐余白は正)。
      eq_max_abs   L= 残差の最大絶対値。<= EQ_TOL 必須 (厳密性は無い)。
    厳密性を円錐と L+/L- にだけ要求し、L= を「violated」誤判定しない。
    """
    eq_max_abs = 0.0
    conic = math.inf
    domain = math.inf
    dom = doc.var_domain()
    for v, kind in enumerate(dom):
        if kind == "L+":
            domain = min(domain, x0[v])
        elif kind == "L-":
            domain = min(domain, -x0[v])
        elif kind == "L=":
            domain = min(domain, -abs(x0[v]))

    # 行別の仿射値 a·x0 + b を 1 pass で累積 (P2-6)。旧実装の ev(r) は行の
    # たびに a_coord 全体を歩く O(nnz×m) で、10^5 nnz × 2.16 万行の qcqp_ball
    # で 68s/件 (実測) かかっていた。累積の加算順は旧実装と同一 (b_coord を
    # 初期値に、a_coord を挿入順に 1 回だけ加算) なので結果はビットレベルで
    # 一致する (test_interior_point_row_accumulation が手で検算できる期望値
    # で固定)。
    rowval: dict[int, float] = dict(doc.b_coord)
    for (r, c), val in doc.a_coord.items():
        rowval[r] = rowval.get(r, 0.0) + val * x0[c]

    def ev(r):
        return rowval.get(r, 0.0)

    for kind, start, end in doc.con_row_blocks():
        rows = list(range(start, end))
        if kind == "F":
            continue
        if kind == "L=":
            eq_max_abs = max(eq_max_abs, max(abs(ev(r)) for r in rows))
        elif kind in ("L+", "L-"):
            for r in rows:
                v = ev(r)
                conic = min(conic, v if kind == "L+" else -v)
        elif kind == "Q":
            head = ev(rows[0])
            tail = [ev(r) for r in rows[1:]]
            conic = min(conic, head - math.sqrt(sum(t * t for t in tail)))
        elif kind == "QR":
            u, v = ev(rows[0]), ev(rows[1])
            w2 = sum(ev(r) ** 2 for r in rows[2:])
            conic = min(conic, 2 * u * v - w2)
    return {
        "conic_slack": None if conic == math.inf else float(conic),
        "domain_min": None if domain == math.inf else float(domain),
        "eq_max_abs": float(eq_max_abs),
    }


def interior_point_ok(rep) -> bool:
    """check_interior_point 報告の健全性判定 (閾値は named const 由来)。"""
    if rep is None:
        return True
    if rep["conic_slack"] is not None and rep["conic_slack"] <= 0.0:
        return False
    if rep["domain_min"] is not None and rep["domain_min"] < -1e-12:
        return False
    return rep["eq_max_abs"] <= EQ_RESID_TOL


def parse_positive_int_list(raw: str, what: str) -> list[int]:
    """カンマ区切りリストを int 解釈し全項の正値を要求 (失敗は ValueError)。

    --scales は旧実装どおり 1e3 表記を許容するため float 経由の int 化、
    --seeds も同解釈 (int の部分のみ有効)。空項目・非数・0 以下は
    ValueError — main() が**いかなる削除・書き込みの前**でも呼ぶ
    (PR#151 N1: 検証を unlink の後に置くと誤入力が既存 suite を壊す)。
    """
    vals: list[int] = []
    for s in raw.split(","):
        if not s.strip():
            raise ValueError(f"--{what}: empty entry in {raw!r}")
        v = float(s)
        if not v.is_integer() or v <= 0:
            raise ValueError(f"--{what}: not a positive integer: {s!r}")
        vals.append(int(v))
    return vals


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/conic_bench")
    ap.add_argument("--scales", default="1000,10000,100000",
                    help="制約 nnz 予算のリスト (1000000 は smoke 用に 1 問のみ)")
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--full-grid", action="store_true",
                    help="10^6 以上でも全 family × seed を生成する")
    ap.add_argument("--no-reference", action="store_true",
                    help="cvxpy オラクルを省略 (manifest の objective は null)")
    ap.add_argument("--no-verify", action="store_true",
                    help="内部点の残差検証を省略")
    ap.add_argument("--oracle-time-limit", type=float, default=180.0)
    ap.add_argument("--oracle-worker", action="store_true",
                    help=argparse.SUPPRESS)  # oracle_objective の内部起動専用
    args = ap.parse_args()
    if not math.isfinite(args.oracle_time_limit) or args.oracle_time_limit <= 0:
        ap.error("--oracle-time-limit must be finite and positive")
    if args.oracle_worker:
        # 生成側の副作用 (out の stale 削除) に触れる前に分岐する。
        return _oracle_worker_run(args.oracle_time_limit)

    # 引数検証は mkdir/unlink より前 (PR#151 N1)。未知 family・非数・
    # 非正値は exit 2、既存 suite と manifest は一切変更しない。
    try:
        budgets = parse_positive_int_list(args.scales, "scales")
        seeds = parse_positive_int_list(args.seeds, "seeds")
    except ValueError as exc:
        print(f"[gen_conic_bench] {exc} — 既存 suite は変更していません",
              file=sys.stderr)
        return 2
    fams = [f.strip() for f in args.families.split(",") if f.strip()]
    unknown = [f for f in fams if f not in FAMILIES]
    if not fams or unknown:
        hint = f"unknown {unknown}; " if unknown else ""
        print(f"[gen_conic_bench] {hint}--families 候補: "
              f"{', '.join(sorted(FAMILIES))} — 既存 suite は変更していません",
              file=sys.stderr)
        return 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("*.cbf"):
        stale.unlink()
    problems = []
    failed: list[str] = []
    for budget in budgets:
        for seed in seeds:
            for fam in fams:
                # 10^6 は通路確認の smoke — 1 問のみ (予算指示)。
                if not args.full_grid and budget >= 1_000_000 and any(
                        p["scale"] == budget for p in problems):
                    continue
                name = f"{fam}_s{seed}_b{budget}"
                doc, aux = FAMILIES[fam](budget, seed)
                errs = check_cbf_structure(doc)
                if errs:
                    print(f"[gen_conic_bench] {name}: STRUCT {errs}",
                          file=sys.stderr)
                    failed.append(name)
                    continue
                text = emit_cbf(doc, header_comment=f"gen_conic_bench {name}")
                path = out / f"{name}.cbf"
                path.write_text(text)
                # 書き出した実ファイルを読み直してオラクルに渡す
                # (生成器内存の意図ではなくファイルを検証する)。
                reread = parse_cbf_text(text)
                if reread.nnz != doc.nnz or reread.m != doc.m or reread.n != doc.n:
                    print(f"[gen_conic_bench] {name}: roundtrip mismatch",
                          file=sys.stderr)
                    failed.append(name)
                    continue
                interior = None if args.no_verify else \
                    check_interior_point(reread, aux["x0"])
                obj, st, dt = (None, "reference_deferred", 0.0)
                if not args.no_reference:
                    obj, st, dt = oracle_objective(reread, args.oracle_time_limit)
                if interior is not None and not interior_point_ok(interior):
                    print(f"[gen_conic_bench] {name}: interior point violated "
                          f"({interior})", file=sys.stderr)
                    failed.append(name)
                problems.append({
                    "problem": name, "family": fam, "scale": budget,
                    "seed": seed, "file": f"{name}.cbf",
                    "sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "n_vars": doc.n, "n_con_rows": doc.m, "nnz": doc.nnz,
                    "n_cones": sum(1 for k, _, _ in doc.con_row_blocks()
                                   if k in ("Q", "QR")),
                    "objective": obj, "oracle_status": st,
                    "oracle_solve_s": round(dt, 3),
                    "interior_check": interior,
                })
                rel = "no-ref" if obj is None else f"{obj:.6f}"
                print(f"[gen_conic_bench] {name}: n={doc.n} m={doc.m} "
                      f"nnz={doc.nnz} oracle={rel} ({st})")
    manifest = {
        "generated_by": "scripts/gen_conic_bench.py (issue 132)",
        "crosscheck": {
            "oracle": "cvxpy + CLARABEL (独立ソルバ; otspot の conic IPM とは別系統)",
            "tol_rel": 1e-4, "tol_abs": 1e-7,
            "note": "otspot 側 eps と oracle 側 tol は独立。不一致判定は run_conic_sweep.py "
                    "の --obj-tol-rel/--obj-tol-abs と manifest の本値の大きい側を使用。",
        },
        "problems": problems,
        "failed_generation": failed,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"[gen_conic_bench] wrote {len(problems)} problems to {out}"
          + (f"; generation failures: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
