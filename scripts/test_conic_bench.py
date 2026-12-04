#!/usr/bin/env python3
"""issue 132 conic bench 基盤の回帰テスト (stdlib; cvxpy があれば数値検証も)。

    実行: python3 scripts/test_conic_bench.py   (exit 0 = green)

張り付いている不変条件:

1) cbflib round-trip: emit → parse → emit がテキスト同値 (ACOORD 全順序)。
   生成器とオラクルが「同じファイル」を見ていることの担保。
2) 変換の不変条件: perm は bijection・円錐 head 不動・nnz 保存、
   objscale/rowsscale は対象キーのみ倍化。
3) QR 円錐 = 回転二次円錐 (2uv >= ||w||^2) の意味論がオラクル側で正しい:
   ||x-c||^2 <= r (定数 head) と解析的最適值 -(Σc_i ± ...) が一致する toy。
   (issue 132 の QCQP 表現はこれに依存 — revert で決定的に fail する。)
4) metamorphic 数値等価 (cvxpy がある環境のみ): perm / objscale / rowsscale の
   オラクル optimum が予測変換 (不変 / alpha 倍 / 不変) に従う。
5) 生成器 manifest: --no-reference でも構造フィールドが揃い、内部点検証が
   全問題 positive slack を報告する。
6) P2-1 seed 再現性: PYTHONHASHSEED を振った別プロセスで同一 CLI 引数の
   CBF がバイト一致 (str hash ランダム化で旧実装はプロセスごとに再現不能)。
7) P2-2 分類非破壊: solver 失敗状態 (MaxIterations/Timeout/Infeasible…) は
   オラクル欠損でも NO_ORACLE に上書きされない。ランナー exit は solver
   失敗を必ず反映 (--skip-generate + オブジェクト値 null の合成 suite)。
8) P2-3 metamorphic unverified: 変換後オラクルが None (欠損/失敗) のとき
   harness_prediction_check は OK ではなく UNVERIFIED、exit != 0。明示的
   --skip-variant-oracle は SKIPPED 開示で exit 0 のまま。
9) P2-4 oracle deadline: オラクル worker が limit を超えて滞留しても
   subprocess 側で kill され、oracle_external_timeout として区別される。
10) P2-5 sweep 生成失敗伝播: 誤 family 名で generator rc!=0 のとき manifest
    が要求と不一致なら exit != 0 (旧 manifest で green exit 不可)。
11) P2-6 内部点検証の 1-pass 累積: 小問題で期待残差を手計算値と一致、
    10^5 で verify 時間 O(nnz) 化を print 報告 (時間アサートはしない)。
12) PR#151 N1 引数先行検証: 不正な --families/--scales/--seeds は既存
    suite の削除・書き込みの前に弾き、実ファイルを無傷に保つ。
13) PR#151 N2 VAR 側円錐 perm 明示 reject: apply_permutation は VAR ブロックに
    Q/QR を持つ入力を ValueError で reject し、metamorphic ランナーは
    その入力を失敗として計上する (黙って落として 0 件 green 不可)。
14) PR#151 N3 オラクルの VAR 側円錐 reject: cbf2cvxpy は構築前に例外、
    worker は区別可能 status ORACLE_UNSUPPORTED_VAR_CONE を返す。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cbflib  # noqa: E402
from cbflib import (CbfDoc, emit_cbf, parse_cbf_text, apply_permutation,
                    scale_objective, scale_rows, check_cbf_structure)  # noqa: E402

HAS_CVXPY = True
try:
    import cvxpy  # noqa: F401
except ImportError:
    HAS_CVXPY = False


def _toy_socp() -> CbfDoc:
    """min -x0-x1、||(x0-1, x1-2)||_2 <= 1 (Q head 定数)、x >= 0。
    解析的最適值: -(3 + sqrt(2))。"""
    doc = CbfDoc(n=2, var_blocks=[("L+", 2)], m=3, con_blocks=[("Q", 3)],
                 obj_a={0: -1.0, 1: -1.0},
                 a_coord={(1, 0): 1.0, (2, 1): 1.0},
                 b_coord={0: 1.0, 1: -1.0, 2: -2.0})
    return doc


def _toy_qcqp() -> CbfDoc:
    """同一可行域を QR (u=1 定数、v=0.5 定数) で表現。optimum も同一。"""
    return CbfDoc(n=2, var_blocks=[("L+", 2)], m=4, con_blocks=[("QR", 4)],
                  obj_a={0: -1.0, 1: -1.0},
                  a_coord={(2, 0): 1.0, (3, 1): 1.0},
                  b_coord={0: 1.0, 1: 0.5, 2: -1.0, 3: -2.0})


def test_roundtrip():
    for doc in (_toy_socp(), _toy_qcqp()):
        t1 = emit_cbf(doc)
        back = parse_cbf_text(t1)
        t2 = emit_cbf(back)
        assert t1 == t2, "emit/parse roundtrip not text-stable"
        assert back.n == doc.n and back.m == doc.m
        assert back.a_coord == doc.a_coord
        assert back.b_coord == doc.b_coord
        assert back.obj_a == doc.obj_a
        assert check_cbf_structure(back) == []
    # 重複エントリは parse が弾く (Rust parser と同じ契約)。ACOORD セクション
    # の宣言カウントを 1 増やし、実エントリを 1 行 appended した不正文書。
    lines = emit_cbf(_toy_socp()).splitlines()
    ai = lines.index("ACOORD")
    lines[ai + 1] = str(int(lines[ai + 1]) + 1)
    bi = lines.index("BCOORD")
    lines.insert(bi, "1 0 5.0")
    bad = "\n".join(lines) + "\n"
    try:
        parse_cbf_text(bad)
        raise AssertionError("duplicate ACOORD not rejected")
    except cbflib.CbfError:
        pass
    # 宣言カウントと実語数がずれた入力も CbfError (IndexError を漏らさない)。
    try:
        parse_cbf_text(bad.replace("ACOORD\n3", "ACOORD\n9"))
        raise AssertionError("short ACOORD section not rejected")
    except cbflib.CbfError:
        pass
    print("[ok] test_roundtrip")


def test_transforms_structural():
    doc = _toy_socp()
    doc.a_coord[(1, 1)] = 0.5   # tail 行を 2 列に伸ばす
    doc.b_coord[0] = 2.0
    perm = apply_permutation(doc, seed=11)
    assert len(perm.a_coord) == len(doc.a_coord), "perm must preserve nnz"
    assert perm.b_coord.keys() == doc.b_coord.keys()
    # Q head (row 0) の仿射式は集合として残る (係数は列置換で写像)。
    assert abs(perm.b_coord[0] - doc.b_coord[0]) < 1e-15
    o2 = scale_objective(doc, 2.0)
    assert all(abs(o2.obj_a[k] - 2.0 * v) < 1e-15 for k, v in doc.obj_a.items())
    assert o2.a_coord == doc.a_coord
    r2 = scale_rows(doc, 0.5)
    assert all(abs(r2.a_coord[k] - 0.5 * v) < 1e-16 for k, v in doc.a_coord.items())
    assert r2.obj_a == doc.obj_a
    try:
        scale_objective(doc, -1.0)
        raise AssertionError("negative obj scale accepted")
    except cbflib.CbfError:
        pass
    print("[ok] test_transforms_structural")


def _oracle(doc):
    import gen_conic_bench as g
    val, st, _dt = g.oracle_objective(doc, 60.0)
    assert st == "optimal", f"toy oracle status {st}"
    assert val is not None, "optimal but no value"
    return val


def test_qr_semantics_against_analytic():
    if not HAS_CVXPY:
        print("[skip] test_qr_semantics_against_analytic (cvxpy 不在)")
        return
    expect = -(3.0 + math.sqrt(2.0))
    for name, doc in (("socp-Q", _toy_socp()), ("qcqp-QR", _toy_qcqp())):
        got = _oracle(doc)
        assert abs(got - expect) < 1e-6, f"{name}: oracle {got} != {expect}"
    print("[ok] test_qr_semantics_against_analytic")


def test_metamorphic_numerical():
    if not HAS_CVXPY:
        print("[skip] test_metamorphic_numerical (cvxpy 不在)")
        return
    rng_doc = CbfDoc(
        n=4, var_blocks=[("L+", 4)],
        m=6, con_blocks=[("Q", 3), ("QR", 3)],
        obj_a={0: 1.0, 1: -0.4, 2: 0.8, 3: 0.3},
        a_coord={(1, 0): 1.0, (1, 2): -0.5, (2, 1): 1.0, (2, 3): 0.7,
                 (5, 0): 0.6, (5, 3): -0.8},
        # Q: t=2 (定数 head) >= ||(x0-0.5x2+0.3, x1+0.7x3-0.2)||;
        # QR: u=0.25, v=0.5 (定数 head), w=0.6x0-0.8x3-0.1。x=0 で厳密内部。
        b_coord={0: 2.0, 1: 0.3, 2: -0.2, 3: 0.25, 4: 0.5, 5: -0.1})
    base = _oracle(rng_doc)
    assert math.isfinite(base)
    perm_obj = _oracle(apply_permutation(rng_doc, seed=5))
    assert abs(perm_obj - base) <= 1e-6 * max(1.0, abs(base)), "perm changed opt"
    for alpha in (2.0, 0.5):
        got = _oracle(scale_objective(rng_doc, alpha))
        assert abs(got - alpha * base) <= 1e-6 * max(1.0, abs(base)), \
            f"objscale {alpha}: {got} != {alpha * base}"
        got = _oracle(scale_rows(rng_doc, alpha))
        assert abs(got - base) <= 1e-6 * max(1.0, abs(base)), \
            f"rowsscale {alpha}: {got} != {base}"
    print("[ok] test_metamorphic_numerical")


def test_generator_manifest():
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "suite"
        rc = subprocess.run(
            [sys.executable, str(HERE / "gen_conic_bench.py"),
             "--out", str(out), "--scales", "300,2000", "--seeds", "7",
             "--families", "socp_ball,socp_portfolio,qcqp_ball,qcqp_portfolio",
             "--no-reference"],
            capture_output=True, text=True)
        assert rc.returncode == 0, rc.stderr + rc.stdout
        man = json.loads((out / "manifest.json").read_text())
        assert len(man["problems"]) == 8
        for p in man["problems"]:
            assert p["objective"] is None  # --no-reference
            assert p["nnz"] > 0 and p["n_vars"] > 0 and p["n_cones"] >= 1
            assert (out / p["file"]).exists()
            assert man["crosscheck"]["tol_rel"] > 0
            # 被覆 sentinel: 全列が何らかの制約に現れること。帯開始の格子化
            # バグ (初回実測) は n > d*band の列を制約から消し、qcqp_ball を
            # 真に非有界化させた — 旧実装ではこの assert が決定的に fail。
            doc = parse_cbf_text((out / p["file"]).read_text())
            covered = {c for (_, c) in doc.a_coord}
            assert covered == set(range(doc.n)), \
                f"{p['problem']}: {doc.n - len(covered)} uncovered columns"
        # 内部点検証 (python 側再評価) — 円錐厳密余白 >0 / 領域 >=0 を全問題で。
        import gen_conic_bench as g
        for p in man["problems"]:
            doc = parse_cbf_text((out / p["file"]).read_text())
            fam = getattr(g, "gen_" + p["family"])
            doc2, aux = fam(p["scale"], p["seed"])
            rep = g.check_interior_point(doc2, aux["x0"])
            assert g.interior_point_ok(rep), f"{p['problem']}: {rep}"
    print("[ok] test_generator_manifest")


def test_seed_determinism_across_processes():
    """P2-1: PYTHONHASHSEED を振った別プロセスで生成がバイト一致すること。

    旧実装 `hash((seed, budget, family)) & 0xFFFFFFFF` は str を含む tuple
    のため PYTHONHASHSEED でプロセスごとに乱数化され、同一 CLI seed でも
    生成インスタンスが再現不能だった (このテストは旧実装で決定的に赤 —
    ベンチ比較・失敗再現の前提が壊れる)。blake2b ダイジェスト導出への変更
    で固定する。
    """
    def _gen(hashseed: str, out: Path) -> dict:
        env = dict(os.environ, PYTHONHASHSEED=hashseed)
        rc = subprocess.run(
            [sys.executable, str(HERE / "gen_conic_bench.py"),
             "--out", str(out), "--scales", "500", "--seeds", "5",
             "--families",
             "socp_ball,socp_portfolio,qcqp_ball,qcqp_portfolio",
             "--no-reference"],
            capture_output=True, text=True, env=env)
        assert rc.returncode == 0, rc.stderr + rc.stdout
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(out.glob("*.cbf"))}

    with tempfile.TemporaryDirectory() as td:
        runs = {hs: _gen(hs, Path(td) / f"h{hs}") for hs in ("0", "1", "12345")}
    assert len(runs["0"]) == 4, f"expected 4 problems, got {runs['0'].keys()}"
    for hs in ("1", "12345"):
        assert runs[hs] == runs["0"], (
            f"PYTHONHASHSEED={hs} changed generated instances — seed 導出が"
            f"プロセス依存 (再現不能)")
    print("[ok] test_seed_determinism_across_processes")


def _write_fake_solve_env(td: Path, *, objective=None, status="MaxIterations"):
    """runner レベルテスト用の合成 suite (オラクル値 null) + 偽 solve_cbf。

    偽バイナリは measure_solve.py 経由で CSV 1 行 (name,status,obj,iters,t) を
    stdout に出すだけ — solve 通路の検証ではなく exit 判定則の検証用。
    """
    suite = td / "suite"
    suite.mkdir()
    name = "fake_socp_ball_s1_b1000"
    doc = _toy_socp()
    (suite / f"{name}.cbf").write_text(emit_cbf(doc))
    manifest = {
        "crosscheck": {"tol_rel": 1e-4, "tol_abs": 1e-7},
        "problems": [{"problem": name, "family": "socp_ball", "scale": 1000,
                      "seed": 1, "file": f"{name}.cbf", "n_vars": doc.n,
                      "n_con_rows": doc.m, "nnz": doc.nnz, "n_cones": 1,
                      "objective": objective, "oracle_status": "manual",
                      "oracle_solve_s": 0.0, "interior_check": None}],
        "failed_generation": [],
    }
    (suite / "manifest.json").write_text(json.dumps(manifest))
    fake_bin = td / "fake_solve_cbf.py"
    fake_bin.write_text("#!/usr/bin/env python3\n"
                        f"print('{name},{status},1.23,10,0.01')\n")
    fake_bin.chmod(0o755)
    return suite, td / "runs", fake_bin


def _sweep_ns(suite, run_root, fake_bin, td, **over):
    ns = argparse.Namespace(
        suite_root=str(suite), run_root=str(run_root),
        jsonl=str(td / "sweep.jsonl"), csv=str(td / "sweep.csv"),
        table_out=str(td / "sweep.md"), scales="1000", seeds="1",
        families="socp_ball", jobs=1, timeout=30.0, eps="1e-6",
        mem_max="2G", binary=str(fake_bin), obj_tol_rel=1e-5,
        obj_tol_abs=1e-8, skip_generate=True)
    for k, v in over.items():
        setattr(ns, k, v)
    return ns


def test_no_oracle_does_not_mask_solver_failure():
    """P2-2: オラクル欠損が solver 失敗分類を NO_ORACLE に潰さないこと。

    旧実装は expected=None を先頭で無条件に NO_ORACLE と返し、sweep 側が
    NO_ORACLE を FAIL から除外するため、solver 失敗スイープが exit 0 に
    なり得た (timeout/非収束の区別が失われる)。solver 側の確定分類は
    オラクル有無に非依存で返し、オラクル欠損は oracle_used フィールドで
    開示する。このテストは旧実装で赤 (unit + runner 両レベル)。
    """
    import conic_harness as ch
    base = {"run_class": "OK", "solver_status": None, "objective": None}
    cases = [("MaxIterations", "NON_CONVERGED"), ("Stalled", "NON_CONVERGED"),
             ("Timeout", "SOLVER_TIMEOUT"), ("Infeasible", "SOLVER_INFEASIBLE"),
             ("Unbounded", "SOLVER_INFEASIBLE"),
             ("SuboptimalSolution", "NO_OPT_PROOF")]
    for st, want in cases:
        rec = dict(base, solver_status=st)
        got, _rel = ch.classify(rec, None, 1e-4, 1e-7)
        assert got == want, f"{st} + expected=None -> {got} (want {want})"
        got2, _rel2 = ch.classify(dict(rec, objective=1.23), 2.5, 1e-4, 1e-7)
        assert got2 == want, f"{st} + 比較可 -> {got2} (want {want})"
    # Optimal + 予測値欠損は従来どおり比較不能 NO_ORACLE (FAIL 扱いにしない)
    got, _ = ch.classify(dict(base, solver_status="Optimal", objective=1.0),
                        None, 1e-4, 1e-7)
    assert got == "NO_ORACLE", f"Optimal + expected=None -> {got}"
    # runner レベル: オラクル null + solver 失敗 → exit != 0
    with tempfile.TemporaryDirectory() as td:
        suite, run_root, fake_bin = _write_fake_solve_env(
            Path(td), objective=None, status="MaxIterations")
        import run_conic_sweep as rcs
        rc = rcs.cmd_run(_sweep_ns(suite, run_root, fake_bin, Path(td)))
        assert rc != 0, "オラクル欠損+solver 失敗の sweep が exit 0 (握り潰し)"
    print("[ok] test_no_oracle_does_not_mask_solver_failure")


def test_metamorphic_unverified_oracle_fails():
    """P2-3: 変換後オラクル欠損時に harness_prediction_check=OK を出さないこと。

    旧実装は harness_ok=True 初期値 + oracle_val None のとき評価を黙って
    スキップするため、
    1 変換も独立検証せずに 100% OK summary / exit 0 になり得た。修正後は
    オラクル欠損/失敗は UNVERIFIED として exit != 0、明示的
    --skip-variant-oracle のみ SKIPPED 開示で exit 0。旧実装では両ケース
    exit 0 で最初の assert が赤。
    """
    import gen_conic_bench as gcb
    import run_metamorphic as rm
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        suite = td / "suite"
        suite.mkdir()
        base_name = "fake_socp_ball_s1_b1000"
        doc = _toy_socp()
        (suite / f"{base_name}.cbf").write_text(emit_cbf(doc))
        manifest = {
            "crosscheck": {"tol_rel": 1e-4, "tol_abs": 1e-7},
            "problems": [{"problem": base_name, "family": "socp_ball",
                          "scale": 1000, "seed": 1, "file":
                          f"{base_name}.cbf", "n_vars": doc.n, "nnz": doc.nnz,
                          "objective": 1.23, "oracle_status": "manual"}],
        }
        (suite / "manifest.json").write_text(json.dumps(manifest))
        fake_bin = td / "fake_solve_cbf.py"
        # 変換後ファイル名 (base__perm) で Optimal・予測値一致の行を出す。
        fake_bin.write_text("#!/usr/bin/env python3\n"
                            f"print('{base_name}__perm,Optimal,1.23,10,0.01')\n")
        fake_bin.chmod(0o755)

        def _ns(**over):
            ns = argparse.Namespace(
                suite_root=str(suite), out_root=str(td / "out"),
                jsonl=str(td / "meta.jsonl"), table_out=str(td / "meta.md"),
                transforms="perm", max_scale=10000, seeds="1", jobs=1,
                timeout=30.0, eps="1e-6", mem_max="2G", binary=str(fake_bin),
                obj_tol_rel=1e-5, obj_tol_abs=1e-8,
                skip_variant_oracle=False, oracle_time_limit=5.0)
            for k, v in over.items():
                setattr(ns, k, v)
            return ns

        orig = gcb.oracle_objective
        # オラクルを「不在/失敗」に化かす (cvxpy 欠損・solve 失敗相当)。
        gcb.oracle_objective = lambda doc, tl: (
            None, "oracle_error: patched", 0.0)
        try:
            rc = rm.cmd_run(_ns())
            assert rc != 0, "オラクル全件欠損で exit 0 (無検証 OK のまま)"
            recs = [json.loads(line) for line in
                    (td / "meta.jsonl").read_text().splitlines()[1:]]
            assert len(recs) == 1
            assert recs[0]["harness_prediction_check"] == "UNVERIFIED", recs[0]
            md = (td / "meta.md").read_text()
            assert "UNVERIFIED" in md and "1" in md
        finally:
            gcb.oracle_objective = orig
        # 明示 skip は SKIPPED 開示で exit 0 のまま (暗黙欠損とは区別)。
        rc2 = rm.cmd_run(_ns(skip_variant_oracle=True))
        assert rc2 == 0, "明示 --skip-variant-oracle が exit != 0"
        recs2 = [json.loads(line) for line in
                 (td / "meta.jsonl").read_text().splitlines()[1:]]
        assert recs2[0]["harness_prediction_check"] == "SKIPPED", recs2[0]
        assert "SKIPPED" in (td / "meta.md").read_text()
    print("[ok] test_metamorphic_unverified_oracle_fails")


def test_oracle_deadline_enforced():
    """P2-4: oracle-time-limit は solve 実行中に強制効く (滞留させない)。

    旧実装は prob.solve() 完了後に perf_counter を比較するだけで、solve 中の
    deadline を渡さなかった (レビュー再現: mock 0.2s solve + 0.01s limit が
    0.2s ブロックしてから timeout 報告)。修正実装は worker サブプロセス化 +
    solve 内 (CLARABEL time_limit) + wall 側 subprocess timeout の 2 段。
    遅延を模擬する fake worker (sleep) で、所定時間内に制御が戻り
    oracle_external_timeout として区別されることを検証する。旧実装では
    worker seam が存在せず本物 solve が走って assert が赤。
    """
    import gen_conic_bench as g
    doc = _toy_socp()
    orig_cmd = getattr(g, "ORACLE_WORKER_CMD", None)
    orig_grace = getattr(g, "ORACLE_PROCESS_GRACE_S", None)
    try:
        # kill 通路検証用の fake worker (cvxpy import がないので grace を
        # 短くしてよい — grace はテスト seam)。
        g.ORACLE_WORKER_CMD = [sys.executable, "-c",
                               "import time; time.sleep(30)"]
        g.ORACLE_PROCESS_GRACE_S = 0.5
        t0 = time.perf_counter()
        val, st, _dt = g.oracle_objective(doc, 0.2)
        elapsed = time.perf_counter() - t0
        assert val is None, f"timeout なのに値を返した: {val}"
        assert "external_timeout" in st, f"区別不能な status: {st}"
        assert elapsed < 5.0, f"kill deadline 未強制: {elapsed:.1f}s 滞留"
    finally:
        if orig_cmd is not None:
            g.ORACLE_WORKER_CMD = orig_cmd
        if orig_grace is not None:
            g.ORACLE_PROCESS_GRACE_S = orig_grace
    # 実 worker 通路の意味論は不変 (toy analytic 値)。cvxpy 不在なら省略。
    if HAS_CVXPY:
        val, st, _dt = g.oracle_objective(doc, 30.0)
        assert st == "optimal", f"worker 経路 status {st}"
        assert val is not None and abs(val + (3.0 + math.sqrt(2.0))) < 1e-6
    print("[ok] test_oracle_deadline_enforced")


def test_sweep_generator_failure_exits_nonzero():
    """P2-5: generator rc!=0 のとき旧 manifest で green exit しないこと。

    旧実装は rc!=0 でも「continuing with the manifest it wrote」で進み、
    綴り誤りの --families では generator が manifest を書き換えず終了 →
    旧 manifest が要求 family 0 問にフィルタされて FAIL ゼロ・exit 0
    (レビュー再現)。修正後は rc!=0 のとき manifest の family/scale/seed
    集合が要求を完全カバーする場合のみ続行可、不一致は exit != 0。
    """
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        suite, run_root, fake_bin = _write_fake_solve_env(
            td, objective=1.23, status="Optimal")
        import run_conic_sweep as rcs
        # 綴り誤り family (generator は rc=2 で manifest を更新しない)。
        # rc=0・manifest 完全一致の正例は実生成が走るため回帰テストでは
        # 検証しない (rc==0 の進行は既存の全 sweep 実測が通る通路)。
        rc = rcs.cmd_run(_sweep_ns(suite, run_root, fake_bin, td,
                                   skip_generate=False, families="socp_bll"))
        assert rc != 0, "誤 family 名の生成失敗が exit 0 (旧 manifest 流用)"
    print("[ok] test_sweep_generator_failure_exits_nonzero")


def test_interior_point_row_accumulation():
    """P2-6: check_interior_point の行値を 1-pass 累積で算出 (値は旧実装と同値)。

    旧 ev(r) は行ごとに a_coord 全体を走査する O(nnz×m) (実測 10^4 nnz で
    0.009s → 10^5 で 0.893s、行数 × nnz の二次成長)。行別の値を 1 pass で
    累積した後、円錐残差は行値から O(1) で計算する。加算順は旧実装と同一
    (b_coord を初期値、a_coord を挿入順に 1 回だけ加算) なのでビットレベル
    で同一値 — 期待値は 2 進精確 (dyadic 係数) の手で検算できる小問題を
    ハードコードする。旧実装でもこのテストは green (値の同一性そのものを
    検算しているため) — リファクタ前後で同じ出力が出ることが新旧突合になる。
    """
    import gen_conic_bench as g
    # n=2 (L+ 2 変数)、x0=(1,1):
    #   L= row0: x0+x1-2 = 0                → eq_max_abs  = 0.0
    #   L+ row1: 2*x0 + 0.5 = 2.5           → 円錐余白候補 2.5
    #   Q  rows2-4: head=13 (b のみ)、tail=(3*x0, 4*x1)=(3,4)
    #                                     → 13 - 5     = 8
    #   QR rows5-8: u=x0+1=2、v=2 (b のみ)、w=(0.5*x1, 0.25*x0)=(0.5,0.25)
    #             2uv - ||w||^2 = 8 - (0.25+0.0625)    = 7.6875 (2進精確)
    doc = CbfDoc(n=2, var_blocks=[("L+", 2)], m=9,
                 con_blocks=[("L=", 1), ("L+", 1), ("Q", 3), ("QR", 4)],
                 obj_a={0: 1.0},
                 a_coord={(0, 0): 1.0, (0, 1): 1.0, (1, 0): 2.0,
                          (3, 0): 3.0, (4, 1): 4.0, (5, 0): 1.0,
                          (7, 1): 0.5, (8, 0): 0.25},
                 b_coord={0: -2.0, 1: 0.5, 2: 13.0, 6: 2.0})
    assert check_cbf_structure(doc) == []
    rep = g.check_interior_point(doc, [1.0, 1.0])
    assert rep["eq_max_abs"] == 0.0, rep
    assert rep["conic_slack"] == 2.5, rep        # min(2.5, 8, 7.6875)
    assert rep["domain_min"] == 1.0, rep
    # x0=(0.5, 0.25): L= = 0.5+0.25-2 = -1.25 → eq_max_abs 1.25
    #   L+ = 2*0.5+0.5 = 1.5; Q tail (1.5, 1.0) → 13-sqrt(3.25) ≈ 11.20;
    #   QR: u=1.5, v=2, w=(0.125, 0.125) → 6 - 0.03125 = 5.96875
    #   → conic = min(1.5, 13-sqrt(3.25), 5.96875) = 1.5
    rep2 = g.check_interior_point(doc, [0.5, 0.25])
    assert rep2["eq_max_abs"] == 1.25, rep2
    assert rep2["conic_slack"] == 1.5, rep2
    assert rep2["domain_min"] == 0.25, rep2
    # 規模報告 (時間の assert はしない — 正しさのみ assert)。
    scales = []
    for b in (10000, 100000):
        d, aux = g.gen_qcqp_ball(b, 1)
        t0 = time.perf_counter()
        repb = g.check_interior_point(d, aux["x0"])
        dt = time.perf_counter() - t0
        assert g.interior_point_ok(repb), f"b={b}: {repb}"
        scales.append((d.nnz, d.m, dt))
        print(f"[report] check_interior_point nnz={d.nnz} rows={d.m}: "
              f"{dt:.4f}s")
    # 旧実装の測定値: nnz 10^4 で 0.009s、10^5 で 0.893s (O(nnz×m))。
    print(f"[report] 旧実装実測 0.009s/0.893s に対し "
          f"{scales[0][2]:.4f}s/{scales[1][2]:.4f}s")
    print("[ok] test_interior_point_row_accumulation")


def test_status_class_matches_solver_display():
    """STATUS_CLASS のキーは SolveStatus Display 文字列と一致すること (P2-2 横展開)。

    旧表は Display に無い "Numerical"/"TimeLimit" を持ち、実文字列
    "NumericalError" は SOLVER_UNKNOWN_* に落ちていた (24 問再実測で
    qcqp_ball_s2_b100000 が実際に返した)。キー集合を Rust 側 Display 実装
    から regex で抽出して突合 — 分類表の drift を静的に張る。
    """
    import conic_harness as ch
    import re
    src = (HERE.parent / "otspot-core" / "src" / "problem" / "mod.rs")
    text = src.read_text()
    words = set(re.findall(
        r'SolveStatus::\w+\s*=>\s*write!\(f,\s*"(\w+)"\)', text))
    assert "NumericalError" in words and "FeasiblePoint" in words, \
        "Display 抽出 regex が壊れた (TestInvariant)"
    stale = set(ch.STATUS_CLASS) - words
    assert not stale, f"STATUS_CLASS に Display へ出ない死キー: {sorted(stale)}"
    assert ch.STATUS_CLASS["NumericalError"] == "NON_CONVERGED"
    assert ch.STATUS_CLASS["FeasiblePoint"] == "NO_OPT_PROOF"
    assert ch.STATUS_CLASS["ResourceExhausted"] == "NON_CONVERGED"
    rec = {"run_class": "OK", "solver_status": "NumericalError",
           "objective": -1.0}
    got, _ = ch.classify(rec, -1.0, 1e-4, 1e-7)
    assert got == "NON_CONVERGED", got
    print("[ok] test_status_class_matches_solver_display")


def _var_cone_fixture() -> CbfDoc:
    """PR#151 N2/N3 bot 最小再現: VAR Q 2 (x0 >= |x1|)、x1 = 1、min x0。

    手計算 optimum は 1 (x = (1, 1))。旧実装は perm が Q head を tail へ
    動かせた (optimum -1 の偽問題に化ける) うえ、オラクルは VAR 円錐を
    自由変数として無視し非有界化していた。
    """
    return CbfDoc(n=2, var_blocks=[("Q", 2)], m=1, con_blocks=[("L=", 1)],
                  obj_a={0: 1.0},
                  a_coord={(0, 1): 1.0}, b_coord={0: -1.0})


def test_invalid_args_preserve_existing_suite():
    """PR#151 N1: 生成引数の検証は既存 suite の削除・書き込みより前。

    旧実装は out 下 の *.cbf を unlink した後に family 検証していたため、
    bot 再現手順 (有効な 1 問 suite → --families socp_bll) は exit 2 と
    同時に既存 CBF を全消しした (manifest だけ無傷で不整合)。scales/seeds
    の int 解釈・正値も同様に先行検証する。旧実装では CBF ファイル数の
    assert が赤 (0 != 1)。
    """
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "suite"
        base_cmd = [sys.executable, str(HERE / "gen_conic_bench.py"),
                    "--out", str(out), "--scales", "1000", "--seeds", "1",
                    "--families", "socp_ball", "--no-reference"]
        rc = subprocess.run(base_cmd, capture_output=True, text=True)
        assert rc.returncode == 0, rc.stderr + rc.stdout
        files = {p.name: p.read_bytes() for p in out.glob("*.cbf")}
        assert len(files) == 1, f"valid generation produced {files.keys()}"
        manifest_before = (out / "manifest.json").read_bytes()
        bad_cases = [
            (["--families", "socp_bll"], "unknown family (typo)"),
            (["--families", ", ,"], "empty families"),
            (["--scales", "abc"], "non-numeric scale"),
            (["--scales", "1000,0"], "non-positive scale"),
            (["--seeds", "x"], "non-numeric seed"),
            (["--seeds", "-3"], "negative seed"),
        ]
        for over, why in bad_cases:
            bad = list(base_cmd)
            for i in range(0, len(over), 2):
                bad[bad.index(over[i]) + 1] = over[i + 1]
            rcb = subprocess.run(bad, capture_output=True, text=True)
            assert rcb.returncode != 0, f"{why}: invalid args exited 0"
            after = {p.name: p.read_bytes() for p in out.glob("*.cbf")}
            assert after == files, \
                f"{why}: existing suite mutated/destroyed (rc={rcb.returncode})"
            assert (out / "manifest.json").read_bytes() == manifest_before, \
                f"{why}: manifest rewritten by rejected invocation"
    print("[ok] test_invalid_args_preserve_existing_suite")


def test_perm_rejects_var_side_cones():
    """PR#151 N2: perm は VAR 側 Q/QR 円錐入力を明示 reject すること。

    旧実装は列を円錐 kind だけでグループ化し、VAR 円錐の head を tail へ
    動かす・block を跨ぐ置換を無検証で通した (bot 再現: _var_cone_fixture
    — optimum 1 — に apply_permutation(seed=9000001) を当てると x0=1・
    min x1 の optimum -1 の偽問題になり structure check も素通り = 偽
    metamorphic FAIL)。方針は明示 reject (円錐保存置換は CON ブロック
    変換のみ)。runner 側は reject を失敗として計上し exit に反映する
    (黙って落として 0 件 green は不可 — P2-3 の教訓)。
    旧実装は part1 の assert が赤 (例外なしに素通り)。
    """
    import run_metamorphic as rm
    doc = _var_cone_fixture()
    assert check_cbf_structure(doc) == []
    try:
        apply_permutation(doc, seed=9_000_001)
        raise AssertionError("VAR 側円錐入力に対する perm が reject されていない")
    except ValueError:
        pass
    # runner: reject は「失敗 1 件」として JSONL/md/exit に現れること。
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        suite = td / "suite"
        suite.mkdir()
        base_name = "imported_var_cone_s1_b1000"
        (suite / f"{base_name}.cbf").write_text(emit_cbf(doc))
        manifest = {
            "crosscheck": {"tol_rel": 1e-4, "tol_abs": 1e-7},
            "problems": [{"problem": base_name, "family": "imported",
                          "scale": 1000, "seed": 1, "file":
                          f"{base_name}.cbf", "n_vars": doc.n, "nnz": doc.nnz,
                          "objective": 1.0, "oracle_status": "external"}],
        }
        (suite / "manifest.json").write_text(json.dumps(manifest))
        fake_bin = td / "fake_solve_cbf.py"
        fake_bin.write_text("#!/usr/bin/env python3\n"
                            "print('unused,Optimal,1.0,1,0.01')\n")
        fake_bin.chmod(0o755)
        ns = argparse.Namespace(
            suite_root=str(suite), out_root=str(td / "out"),
            jsonl=str(td / "meta.jsonl"), table_out=str(td / "meta.md"),
            transforms="perm", max_scale=10000, seeds="1", jobs=1,
            timeout=30.0, eps="1e-6", mem_max="2G", binary=str(fake_bin),
            obj_tol_rel=1e-5, obj_tol_abs=1e-8,
            skip_variant_oracle=True, oracle_time_limit=5.0)
        rc = rm.cmd_run(ns)
        assert rc != 0, "VAR 側円錐入力の perm reject が exit に未反映"
        recs = [json.loads(line) for line in
                (td / "meta.jsonl").read_text().splitlines()[1:]]
        assert len(recs) == 1, f"reject 件数が記録に残らない: {recs}"
        assert recs[0]["result"] == "TRANSFORM_UNSUPPORTED_INPUT", recs[0]
        md = (td / "meta.md").read_text()
        assert "TRANSFORM_UNSUPPORTED_INPUT" in md, md
    print("[ok] test_perm_rejects_var_side_cones")


def test_oracle_rejects_var_side_cones():
    """PR#151 N3: オラクルは VAR 側 Q/QR 円錐入力を構築前に reject すること。

    旧実装 (cbf2cvxpy) は VAR 領域を直交種だけ制約化し Q/QR を自由変数の
    まま無視した — bot 再現: _var_cone_fixture の optimum は 1 だが
    オラクルモデルは x0 >= |x1| を欠き非有界 (== 別問題を解いている)。
    方針は構築前の明示 reject で確定 (cvxpy の Soc で足す案はオラクルの
    正しさの証明負担が増えるため不採用)。cbf2cvxpy は例外、worker は
    値を返さず区別可能 status ORACLE_UNSUPPORTED_VAR_CONE を返す。
    旧実装は worker 経路が unbounded を返し red。
    """
    import gen_conic_bench as g
    doc = _var_cone_fixture()
    try:
        cbflib.cbf2cvxpy(doc)
        raise AssertionError("VAR 側円錐入力がオラクル構築を素通りした")
    except cbflib.CbfError:
        pass
    val, st, _dt = g.oracle_objective(doc, 30.0)
    assert val is None, f"VAR 側円錐入力をオラクルが解いた: {val} ({st})"
    assert st == "ORACLE_UNSUPPORTED_VAR_CONE", \
        f"区別可能 status で reject されていない: {st}"
    # CON 形入力 (自己生成 suite の全家族) は従来どおりオラクルが解ける。
    if HAS_CVXPY:
        assert abs(_oracle(_toy_socp()) + (3.0 + math.sqrt(2.0))) < 1e-6
    print("[ok] test_oracle_rejects_var_side_cones")


def main() -> int:
    test_roundtrip()
    test_transforms_structural()
    test_qr_semantics_against_analytic()
    test_metamorphic_numerical()
    test_generator_manifest()
    test_seed_determinism_across_processes()
    test_no_oracle_does_not_mask_solver_failure()
    test_metamorphic_unverified_oracle_fails()
    test_oracle_deadline_enforced()
    test_sweep_generator_failure_exits_nonzero()
    test_interior_point_row_accumulation()
    test_status_class_matches_solver_display()
    test_invalid_args_preserve_existing_suite()
    test_perm_rejects_var_side_cones()
    test_oracle_rejects_var_side_cones()
    print("ALL GREEN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
