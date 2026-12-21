#!/usr/bin/env python3
"""Analytic CBF certificates and runner regression tests (#179), stdlib only.

Run with python3 scripts/test_conic_verify.py. All vectors are hand-derived,
including the permuted and scaled certificate. No solver or verifier helper
computes the expected answers.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from cbflib import CbfDoc, apply_permutation, emit_cbf, scale_objective, scale_rows
from conic_verify import verify_certificate

HERE = Path(__file__).resolve().parent
EPS = 1e-8

# min t + 3u + 2k + 7 with u=2, v=3, (t,v,4) in Q, t<=10, k>=0.
# The last constraint is the empty row 0>=0. At the minimum t=5, k=0.
BASE = CbfDoc(
    4, [("F", 3), ("L+", 1)], 7, [("L=", 2), ("Q", 3), ("L-", 1), ("L+", 1)],
    obj_a={0: 1, 1: 3, 3: 2}, obj_b=7,
    a_coord={(0, 1): 1, (1, 2): 1, (2, 0): 1, (3, 2): 1, (5, 0): 1},
    b_coord={0: -2, 1: -3, 4: 4, 5: -10})
X = (5, 2, 3, 0)
Y = (-3, -0.6)
S = X + (0, 0, 5, 3, 4, 5, 0)
Z = (0, 0, 0, 2, 3, 0.6, 1, -0.6, -0.8, 0, 0)


def dump(x=X, y=Y, s=S, z=Z, obj=11, status="Optimal"):
    # Even deliberately wrong vectors claim zero residuals in their header.
    lines = [f"# otspot-dump status={status} iters=1 obj={obj} nx={len(x)} "
             f"ny={len(y)} nslots={len(s)} rp=0 rd=0 comp=0"]
    for tag, values in (("x", x), ("y", y), ("s", s), ("z", z)):
        lines.extend((f"@@ {tag}", " ".join(map(str, values))))
    return "\n".join(lines) + "\n"


class CertificateTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.cbf = self.root / "toy.cbf"
        self.cbf.write_text(emit_cbf(BASE))
        self.path = self.root / "dump.txt.unscaled"

    def check(self, valid, text, *, objective=18, status="Optimal", eps=EPS, **kw):
        if text is None:
            self.path.unlink(missing_ok=True)
        else:
            self.path.write_text(text)
        rec = verify_certificate(self.cbf, self.path, objective=objective,
                                 status=status, eps=eps, **kw)
        self.assertIs(rec["verified"], valid, rec)
        self.assertIsInstance(rec["reason"], str)
        self.assertIsInstance(rec["metrics"], dict)
        self.assertEqual(rec["eps"], eps)
        json.dumps(rec, allow_nan=False)
        if valid:
            self.expect_optimum(rec["metrics"]["solved"], objective)
        else:
            self.assertTrue(rec["reason"])
        return rec["metrics"]

    def expect_optimum(self, metrics, value):
        for key in ("primal_objective", "dual_objective"):
            self.assertAlmostEqual(metrics[key], value)
        for check in ("primal", "primal_cone", "dual_cone", "stationarity",
                      "complementarity", "gap", "objective", "dump_objective",
                      "equality_dual"):
            for suffix in ("abs", "rel"):
                self.assertAlmostEqual(metrics[f"{check}_{suffix}"], 0.0)

    def test_soc_and_signed_rows(self):
        self.check(True, dump())
        # max x+7 subject to x-2<=0. The dump uses -x and positive z.
        doc = CbfDoc(1, [("F", 1)], 1, [("L-", 1)], maximize=True,
                     obj_a={0: 1}, obj_b=7, a_coord={(0, 0): 1}, b_coord={0: -2})
        self.cbf.write_text(emit_cbf(doc))
        self.check(True, dump((2,), (), (2, 0), (0, 1), -2), objective=9)
        self.check(False, dump((2,), (), (2, 0), (0, -1), -2), objective=9)

    def test_equality_order(self):
        # y contains CON before VAR, whereas the dump slots put VAR first.
        doc = CbfDoc(2, [("L=", 1), ("F", 1)], 1, [("L=", 1)],
                     obj_a={0: 2, 1: 3}, a_coord={(0, 1): 1}, b_coord={0: -2})
        self.cbf.write_text(emit_cbf(doc))
        args = dict(x=(0, 2), s=(0, 2, 0), z=(2, 0, 3), obj=6)
        self.check(True, dump(y=(-3, -2), **args), objective=6)
        self.check(False, dump(y=(-2, -3), **args), objective=6)

    def test_rotated_cone_boundary(self):
        # min x with (x,1,2) in QR has x=2. The supporting dual is
        # (1,2,-2). Both heads in the dump are in SOC coordinates.
        doc = CbfDoc(1, [("F", 1)], 3, [("QR", 3)], obj_a={0: 1},
                     a_coord={(0, 0): 1}, b_coord={1: 1, 2: 2})
        self.cbf.write_text(emit_cbf(doc))
        h = 1 / math.sqrt(2)
        s = (2, 3*h, h, 2)
        z = (0, 3*h, -h, -2)
        self.check(True, dump((2,), (), s, z, 2), objective=2)
        self.check(False, dump((2,), (), (2, 2, 1, 2), z, 2), objective=2)
        self.check(False, dump((2,), (), s, (0, 3*h, h, -2), 2), objective=2)

    def test_violations_despite_matching_objective(self):
        for name, fields in [
            ("equality", dict(x=(5, 2, 4, 0))),
            ("free slot", dict(s=(0,) + S[1:])),
            ("multiplier sign", dict(y=(3, 0.6))),
            ("inequality slack", dict(s=S[:-2] + (0, 0))),
            ("stationarity", dict(z=Z[:3] + (1,) + Z[4:])),
            ("dual cone", dict(z=Z[:-1] + (-1,))),
            ("SOC dual", dict(z=Z[:7] + (-2,) + Z[8:])),
            ("internal objective", dict(obj=-11)),
        ]:
            with self.subTest(name=name):
                self.check(False, dump(**fields))
        # x=6 is feasible and z remains dual feasible, but the gap is 1.
        metrics = self.check(False, dump(x=(6, 2, 3, 0), obj=12,
                                         s=(6, 2, 3, 0, 0, 0, 6, 3, 4, 4, 0)),
                             objective=19)["solved"]
        self.assertAlmostEqual(metrics["gap_abs"], 1)
        self.assertAlmostEqual(metrics["complementarity_abs"], 1)

    def test_primal_cone_violation_with_exact_affine_slacks(self):
        # Keep the primal equalities, reported objective and all cone rows
        # consistent with x, except that (4,3,4) is outside the SOC.
        metrics = self.check(False, dump(x=(4, 2, 3, 0), obj=10,
                                         s=(4, 2, 3, 0, 0, 0, 4, 3, 4, 6, 0)),
                             objective=17)["solved"]
        self.assertEqual(metrics["primal_abs"], 0)
        self.assertGreater(metrics["primal_cone_abs"], 0)

    def test_invalid_artifacts(self):
        for text in [None, "", dump().split("@@ z")[0], dump(z=Z[:-1]),
                     dump() + "@@ x\n5 2 3 0\n", dump(status="Infeasible")]:
            with self.subTest(text=text):
                self.check(False, text)
        for status in ("Infeasible", "Unbounded", "NumericalError", "Timeout"):
            with self.subTest(status=status):
                self.check(False, dump(status=status), status=status)
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                for key, values in (("x", X), ("y", Y), ("s", S), ("z", Z)):
                    self.check(False, dump(**{key: (value,) + values[1:]}))
                self.check(False, dump(), objective=value)
                self.check(False, dump(obj=value))
        self.check(False, dump(), objective=None)
        self.check(False, dump(), objective=17)

    def test_nonoptimal_csv_with_optimal_dump(self):
        for status in ("Infeasible", "Unbounded", "NumericalError", "Timeout", ""):
            with self.subTest(status=status):
                self.check(False, dump(), status=status)

    def test_rounded_products_cannot_prove_equality(self):
        # All operands are exactly representable. Rounding the first product
        # to f64 before summing erases the entire equality violation.
        n = 2**27
        x = (n + 1, 1)
        self.assertEqual((n - 1) * x[0] - n**2 * x[1], -1)
        doc = CbfDoc(2, [("F", 2)], 1, [("L=", 1)],
                     a_coord={(0, 0): n - 1, (0, 1): -(n**2)})
        self.cbf.write_text(emit_cbf(doc))
        self.check(False, dump(x, (0,), x + (0,), (0, 0, 0), 0), objective=0)

    def test_duplicate_coordinates(self):
        # The Rust CBF parser rejects duplicates even when summing them
        # would reproduce the same model.
        lines = emit_cbf(BASE).splitlines()
        for section in ("OBJACOORD", "ACOORD", "BCOORD"):
            with self.subTest(section=section):
                edited = lines.copy()
                idx = edited.index(section) + 1
                edited[idx] = str(int(edited[idx]) + 1)
                edited.insert(idx + 1, edited[idx + 1].rsplit(" ", 1)[0] + " 0")
                self.cbf.write_text("\n".join(edited) + "\n")
                self.check(False, dump())

    def test_original_after_permutation_and_scaling(self):
        original = self.root / "original.cbf"
        original.write_text(emit_cbf(BASE))
        # Seed 1 maps old columns to (1,2,0,3), swaps equality rows and
        # swaps SOC tails. Slack scales by 2, cone dual by 6/2, VAR dual by 6.
        moved = scale_objective(scale_rows(apply_permutation(BASE, 1), 2), 6)
        self.cbf.write_text(emit_cbf(moved))
        text = dump(x=(3, 5, 2, 0), y=(-1.8, -9), obj=66,
                    s=(3, 5, 2, 0, 0, 0, 10, 8, 6, 10, 0),
                    z=(0, 0, 0, 12, 1.8, 9, 3, -2.4, -1.8, 0, 0))
        options = dict(original=original, permutation_seed=1, row_scale=2,
                       objective_scale=6, objective=108)
        metrics = self.check(True, text, **options)
        self.expect_optimum(metrics["original"], 18)
        for key, bad in (("permutation_seed", 0), ("row_scale", 1),
                         ("objective_scale", 1)):
            with self.subTest(key=key):
                self.check(False, text, **{**options, key: bad})
        # Still solves the transformed CBF, but the source now requires u=3.
        original.write_text(emit_cbf(BASE).replace("0 -2.0", "0 -3.0"))
        self.check(False, text, **options)

    def test_original_required_even_if_scaled_witness_passes(self):
        # min k over k >= 0. A false zero dual incurs unit stationarity
        # error, hidden by the absolute tolerance only in the scaled model.
        doc = CbfDoc(1, [("L+", 1)], 1, [("L+", 1)], obj_a={0: 1})
        original = self.root / "source.cbf"
        original.write_text(emit_cbf(doc))
        factor = EPS / 2
        self.cbf.write_text(emit_cbf(scale_objective(doc, factor)))
        text = dump((0,), (), (0, 0), (0, 0), 0)
        metrics = self.check(False, text, original=original, objective=0,
                             objective_scale=factor)
        self.assertEqual(metrics["solved"]["stationarity_rel"], factor)
        self.assertEqual(metrics["original"]["stationarity_rel"], 1)
        self.assertTrue(all(value <= EPS for key, value in metrics["solved"].items()
                            if key.endswith("_rel")))

    def test_relative_tolerance_boundary(self):
        # A slack of 5 reported as 4 has relative error 1/5. Perturbing
        # this inactive row leaves the objectives and complementarity intact.
        text = dump(s=S[:-2] + (4, 0))
        for eps, ok in ((0.2, True), (math.nextafter(0.2, 0.), False)):
            self.path.write_text(text)
            rec = verify_certificate(self.cbf, self.path, status="Optimal",
                                     objective=18, eps=eps)
            self.assertIs(rec["verified"], ok, rec)
            self.assertEqual(rec["metrics"]["solved"]["primal_abs"], 1)
            self.assertEqual(rec["metrics"]["solved"]["primal_rel"], 0.2)

    def test_runner_fails_closed(self):
        # Reuse the same output directory. A missing dump must never inherit
        # a successful certificate from an earlier solve.
        manifest = dict(crosscheck=dict(tol_rel=EPS, tol_abs=EPS), problems=[
            dict(problem="toy", file="toy.cbf", family="socp_ball", scale=1,
                 n_vars=BASE.n, nnz=BASE.nnz, seed=1, objective=18,
                 oracle_status="analytic")])
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        solver = self.root / "fake_solver"
        output = self.root / "results.jsonl"
        common = ["--suite-root", self.root, "--binary", solver, "--jsonl", output,
                  "--table-out", self.root / "table.md", "--jobs", "1",
                  "--verify-certificate"]
        sweep = ["--skip-generate", "--run-root", self.root / "runs", "--scales",
                 "1", "--csv", self.root / "sweep.csv"]
        meta = ["--out-root", self.root / "meta", "--transforms", "rowsscale2",
                "--skip-variant-oracle"]
        scaled = dump(y=(-1.5, -0.3), s=X + (0, 0, 10, 6, 8, 10, 0),
                      z=(0, 0, 0, 2, 1.5, 0.3, 0.5, -0.3, -0.4, 0, 0))
        for script, args, valid in (("run_conic_sweep.py", sweep, dump()),
                                    ("run_metamorphic.py", meta, scaled)):
            for kind, text in (("ok", valid), ("missing", None),
                               ("bad", valid.replace("@@ x\n5 2 3", "@@ x\n5 2 4"))):
                with self.subTest(script=script, kind=kind):
                    solver.write_text(f"""#!{sys.executable}
import sys
from pathlib import Path
name = Path(sys.argv[-1]).stem
text = {text!r}
if text is not None:
    out = Path(sys.argv[sys.argv.index('--dump') + 1]) / name
    out.mkdir(parents=True, exist_ok=True)
    (out / 'dump.txt.unscaled').write_text(text)
print(name + ',Optimal,18,1,0.001')
""")
                    solver.chmod(0o755)
                    output.unlink(missing_ok=True)
                    result = subprocess.run(
                        [sys.executable, HERE / script, *common, *args],
                        capture_output=True, text=True, timeout=30)
                    ok = kind == "ok"
                    self.assertEqual(result.returncode, 0 if ok else 1, result)
                    _, rec = map(json.loads, output.read_text().splitlines())
                    self.assertEqual(rec["solver_status"], "Optimal")
                    self.assertEqual(rec["result"], "OK" if ok else "CERTIFICATE_FAILED")
                    self.assertIs(rec["certificate"]["verified"], ok)
                    if ok and script == "run_metamorphic.py":
                        self.expect_optimum(rec["certificate"]["metrics"]["original"], 18)


if __name__ == "__main__":
    unittest.main()
