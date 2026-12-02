#!/usr/bin/env python3
"""issue 121 計測 MVP 生成器・レコーダの回帰テスト (stdlib / pytest 不要)。

    実行: python3 scripts/test_gen_measure_mvp.py   (exit 0 = green)
    CI:   .github/workflows/measure-mvp.yml が smoke 前に実行。

張り付いている回帰:

1) QP 対角不変条件 (P2 レビュー follow-up)。旧実装は対称行列の優対角判定を
   格納 upper 側のみで数えており (diag = bw*1.5 + U(0.5,1))、行和は鏡像の
   lower 側 entry を含まないため優対角を保証していなかった。実測で full tier
   の行優対角違反 (qp_small_s1: 2 行、qp_medium_*: 7 行)。新実装は対称化後
   行和 R_i に margin を加算して diag を置くため、導出シーケンスが決定的な
   実 baseline シード (derive_seed) の上で不変条件を主張すれば、旧実装へ
   revert すると決定的に fail する (sentinel 性)。
2) measure_report.py の µs 分解能パーサ: PARSE_DONE/SOLVE_DONE が
   マイクロ秒 (小数 6 桁) の行を correct な ms 値へ変換すること
   (Rust 側 {:.6}s 化とレコーダ側の対応の突合)。
3) measure_report.py の null 規律が OK 以外の全 run_class
   (KILLED_UNKNOWN / CRASH / MISSING_RUN 含む) に適用されること
   (以前は EXTERNAL_TIMEOUT / MEMCG_OOM のみ)。
"""
from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gen = _load("gen_measure_mvp", "gen_measure_mvp.py")
rep = _load("measure_report", "measure_report.py")

# gen_qp の band width (実装ハードコード値と同期させること。ずれたら
# margin 計算もずれるので、このテストの意図そのものが変わる)。
BW = 6

FAILURES: list[str] = []


def check(cond: bool, msg: str) -> None:
    if not cond:
        FAILURES.append(msg)


def _sym_row_slack(q_entries, n: int) -> float:
    """min_i (q_ii - sum_{j!=i} |q_ij|)、upper/lower 両側を数えた対称化行和で。"""
    diag = [0.0] * n
    off = [0.0] * n
    for (i, j, v) in q_entries:
        if i == j:
            diag[i] = v
        else:
            # 対称行列: 格納 (i,j) は行 i と行 j (鏡像 lower 側) 両方に効く。
            off[i] += abs(v)
            off[j] += abs(v)
    return min(diag[i] - off[i] for i in range(n))


def test_qp_row_dd_baseline_seeds() -> None:
    """実 baseline シード (full tier) 対称化行で厳密行優対角 + margin。"""
    margin = gen.qp_diag_margin(BW)
    for scale, n in (("small", 3000), ("medium", 12000), ("large", 40000)):
        for seed in (1, 2):
            rng = random.Random(gen.derive_seed("qp", scale, seed))
            q = gen._banded_spd_q(n, BW, rng)
            slack = _sym_row_slack(q, n)
            check(slack >= 0.5 * margin,
                  f"row DD slack {slack:.3f} < half margin {0.5 * margin:.3f} "
                  f"at qp_{scale}_s{seed} (revert of the symmetrized-row-sum "
                  f"diagonal fix reproduces this failure)")


def test_qp_row_dd_extra_seeds() -> None:
    """baseline 未使用の追加シードでも同不変条件 (偶発通過の排除)。"""
    margin = gen.qp_diag_margin(BW)
    for scale, n in (("small", 120), ("medium", 240)):
        for seed in (3, 4, 5, 6):
            rng = random.Random(gen.derive_seed("qp", scale, seed))
            q = gen._banded_spd_q(n, BW, rng)
            slack = _sym_row_slack(q, n)
            check(slack >= 0.5 * margin,
                  f"row DD slack {slack:.3f} < half margin at "
                  f"qp_{scale}_s{seed} (extra seed)")


def test_margin_constant_properties() -> None:
    """margin と条件数上限の設計関係: κ <= (2 + factor)/factor <= 1.8。"""
    margin = gen.qp_diag_margin(BW)
    check(margin > 0.0, "margin must be positive")
    kappa_ub = (2.0 * BW * gen.QP_OFFDIAG_ABS_UB + margin) / margin
    check(kappa_ub <= 1.8 + 1e-9, f"kappa bound {kappa_ub} exceeds design 1.8")


def test_banded_pd_still_proves() -> None:
    """Gershgorin 不変条件をくぐった Q が banded Cholesky を無 fixup で通過。"""
    rng = random.Random(gen.derive_seed("qp", "small", 7))
    q = gen._banded_spd_q(500, BW, rng)
    gen._verify_row_dd(q, 500, BW)
    gen._verify_banded_pd(q, 500, BW)


def test_done_lines_microsecond_precision() -> None:
    """µs 表記 (小数 6 桁) の PARSE_DONE/SOLVE_DONE を ms へ正確変換。"""
    log = (
        "PARSE_DONE: problem (0.001234s)\n"
        "SOLVE_START: problem\n"
        "SOLVE_DONE: problem Optimal (1.234567s)\n"
    )
    rec = rep.parse_qps_log(log)
    check(abs(rec["parse_ms"] - 1.234) < 1e-9,
          f"parse_ms {rec['parse_ms']} != 1.234 (µs quantization lost?)")
    check(abs(rec["solve_ms"] - 1234.567) < 1e-6,
          f"solve_ms {rec['solve_ms']} != 1234.567 (µs quantization lost?)")


def _base_record(**over) -> dict:
    r: dict = {k: None for k in rep.REQUIRED_KEYS}
    r["counters"] = {}
    r.update({"run_class": "OK", "wall_ms": 100,
              "alloc_bytes": None, "alloc_count": None})
    r.update(over)
    return r


def test_null_discipline_all_non_ok_classes() -> None:
    """killed 規律は OK 以外の全 run_class に及ぶ (CRASH 残骸の素通し禁止)。"""
    for rc in ("EXTERNAL_TIMEOUT", "MEMCG_OOM", "KILLED_UNKNOWN", "CRASH",
               "MISSING_RUN"):
        bad = _base_record(run_class=rc, objective=1.0, counters={"nodes": 3})
        errs = rep.check_record(bad, 0)
        check(any("killed runs must keep objective/counters null" in e
                  for e in errs),
              f"null discipline not enforced for run_class={rc}")
    good = _base_record(run_class="CRASH", wall_ms=None, exit_code=1)
    errs = rep.check_record(good, 0)
    check(not any("killed" in e for e in errs),
          f"clean CRASH record wrongly flagged: {errs}")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            FAILURES.append(f"{t.__name__}: {e}")
            print(f"FAIL {t.__name__}: {e}")
    if FAILURES:
        print(f"\n{len(FAILURES)} FAILURE(S)", file=sys.stderr)
        return 1
    print(f"\nOK: {len(tests)} tests green")
    return 0


if __name__ == "__main__":
    sys.exit(main())
