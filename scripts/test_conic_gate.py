"""Self-contained sweep gate tests. Never generate a real million-entry fixture."""
import argparse
import hashlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gen_conic_bench as gen
import run_conic_sweep as sweep


class Gate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_million_full_grid(self):
        argv = ["gen", "--full-grid", "--out", str(self.root), "--no-reference",
                "--scales", "1000000", "--seeds", "1,2"]
        tiny = gen.FAMILIES["socp_ball"]
        with patch.object(sys, "argv", argv), patch.dict(
                gen.FAMILIES, {f: lambda _, seed: tiny(1000, seed) for f in gen.FAMILIES}):
            self.assertEqual(gen.main(), 0)
        rows = json.loads((self.root / "manifest.json").read_text())["problems"]
        self.assertEqual(len(rows), 8)
        self.assertEqual({(p["seed"], p["family"]) for p in rows},
                         {(s, f) for s in (1, 2) for f in gen.FAMILIES})

    def run_case(self, *, mode="strict", rows=None, status="Optimal", certificate=True,
                 verify=False, objective=2., solver=None, **options):
        root = self.root
        if rows is None:
            rows = [{}]
        problems = []
        for i, fields in enumerate(rows):
            row = dict(problem=f"case{i}", file=f"case{i}.cbf", family="socp_ball",
                       scale=1000, seed=1, nnz=1, n_vars=1, objective=2., oracle_status="optimal")
            row.update(fields)
            content = row.pop("content", str(i))
            (root / row["file"]).write_text(content)
            if not row.pop("without_sha", False):
                row.setdefault("sha256", hashlib.sha256(content.encode()).hexdigest())
            problems.append(row)
        manifest = dict(crosscheck=dict(tol_rel=1e-4, tol_abs=1e-7), problems=problems)
        (root / "manifest.json").write_text(json.dumps(manifest))
        output = root / "out.jsonl"
        output.unlink(missing_ok=True)
        args = argparse.Namespace(
            suite_root=root, run_root=root, binary=sys.executable, skip_generate=True,
            families="socp_ball", scales="1000", seeds="1", jobs=1, eps="1e-6",
            timeout=10., mem_max="1G", mode=mode, verify_certificate=verify,
            obj_tol_rel=1e-5, obj_tol_abs=1e-8, jsonl=output, csv=root / "out.csv",
            table_out=root / "out.md")
        vars(args).update(options)

        def solve(**kwargs):
            rec = dict(run_class="OK", solver_status=status, objective=objective,
                       solver_iters=1, wall_ms=1, process_maxrss_bytes=1,
                       cgroup_memory_peak_bytes=None)
            if certificate is not None and kwargs["verify_certificate"]:
                rec["certificate"] = dict(verified=certificate, eps=1e-6,
                                          metrics={"solved": {"gap_rel": 0.}},
                                          reason="OK" if certificate else "gap")
            return rec

        with patch.object(sweep, "solve_one", solver or solve):
            code = sweep.cmd_run(args)
        self.records = list(map(json.loads, output.read_text().splitlines())) if output.exists() else []
        return code

    def test_generator_failure_cannot_use_a_complete_old_manifest(self):
        with patch.object(sweep.subprocess, "run",
                          side_effect=sweep.subprocess.CalledProcessError(1, ["gen"])) as launch:
            self.assertEqual(self.run_case(skip_generate=False, oracle_time_limit=7.), 2)
        command = launch.call_args.args[0]
        self.assertIn("--full-grid", command)
        self.assertEqual(float(command[command.index("--oracle-time-limit") + 1]), 7.)
        self.assertFalse(self.records)

    def test_strict_success_requires_certificate(self):
        self.assertEqual(self.run_case(), 0)
        self.assertTrue(self.records[1]["certificate"]["verified"])
        self.assertEqual(len(self.records[1]["sha256"]), 64)
        self.assertEqual(self.records[0]["_meta"]["options"]["mode"], "strict")

    def test_missing_certificate(self):
        for cert in (None, "false"):
            with self.subTest(cert=cert):
                self.assertEqual(self.run_case(certificate=cert), 2)

    def test_objective_agreement_does_not_excuse_invalid_witness(self):
        self.assertEqual(self.run_case(certificate=False), 1)
        self.assertEqual(self.records[1]["result"], "CERTIFICATE_FAILED")
        self.assertEqual(self.run_case(objective=3.), 1)
        self.assertEqual(self.records[1]["result"], "OBJ_MISMATCH")

    def test_modes(self):
        self.assertEqual(self.run_case(mode="crosscheck", certificate=None), 0)
        for mode in ("smoke", "crosscheck"):
            self.assertEqual(self.run_case(mode=mode, verify=True, certificate=False), 1)
        missing = [dict(objective=None, oracle_status="reference_deferred")]
        self.assertEqual(self.run_case(mode="smoke", rows=missing), 0)
        self.assertEqual(self.records[1]["result"], "NO_ORACLE")
        for mode in ("crosscheck", "strict"):
            for row in (missing[0], dict(oracle_status="oracle_error"),
                        dict(objective=float("nan")), dict(oracle_status="optimal_inaccurate")):
                with self.subTest(mode=mode, row=row):
                    self.assertEqual(self.run_case(mode=mode, rows=[row]), 2)

    def test_missing_digest_or_same_bytes_under_another_seed(self):
        self.assertEqual(self.run_case(rows=[dict(without_sha=True)]), 2)
        self.assertEqual(self.run_case(rows=[{}, dict(content="0", seed=2)], seeds="1,2"), 2)

    def test_crosscheck_does_not_reuse_measurement_sidecars(self):
        def no_measurement(**kwargs):
            stale = kwargs["run_root"] / kwargs["name"] / "run.env"
            return dict(run_class="OK" if stale.exists() else "MISSING_RUN",
                        solver_status="Optimal", objective=2., solver_iters=1, wall_ms=1,
                        process_maxrss_bytes=1, cgroup_memory_peak_bytes=None)
        (self.root / "case0").mkdir()
        (self.root / "case0/run.env").write_text("RUN_CLASS=OK")
        self.assertEqual(self.run_case(mode="crosscheck", solver=no_measurement), 2)

    def test_failed_solver_status_retained(self):
        self.assertEqual(self.run_case(status="NumericalError", certificate=False), 1)
        self.assertEqual(self.records[1]["solver_status"], "NumericalError")
        self.assertEqual(self.records[1]["result"], "NON_CONVERGED")

    def test_request_is_a_product_not_marginal_coverage(self):
        for case in (dict(rows=[]), dict(rows=[{}, {}]), dict(seeds="1,1"),
                     dict(rows=[{}, dict(seed=2, problem="case0")], seeds="1,2"),
                     dict(rows=[{}, dict(seed=2, file="case0.cbf")], seeds="1,2"),
                     dict(rows=[dict(sha256="stale")]),
                     dict(rows=[{}, dict(seed=2, family="qcqp_ball")],
                          families="socp_ball,qcqp_ball", seeds="1,2"),
                     dict(scales="1000000", rows=[dict(scale=1000000)], seeds="1,2")):
            with self.subTest(case=case):
                self.assertEqual(self.run_case(**case), 2)
                self.assertEqual(self.records, [])

    def test_reversed_blocks_restore_equality_order_and_cone_coordinates(self):
        from cbflib import CbfDoc, emit_cbf
        from conic_verify import verify_certificate
        from run_metamorphic import build_variants
        from test_conic_verify import dump

        # x=2, y=3. Both cones are strictly feasible, so all their duals vanish.
        base = CbfDoc(2, [("F", 2)], 7, [("L=", 1), ("Q", 2), ("L=", 1), ("QR", 3)],
                      obj_a={0: 1, 1: 2}, b_coord={0: -2, 2: 1, 3: -3, 6: 1},
                      a_coord={(0, 0): 1, (1, 0): 1, (3, 1): 1, (4, 0): 1, (5, 1): 1})
        [(name, variant, transform)] = build_variants(base, "xy", ["blockperm"], 1)
        self.assertEqual(variant.con_blocks, [("QR", 3), ("L=", 1), ("Q", 2), ("L=", 1)])
        self.assertEqual(variant.b_coord, {2: 1, 3: -3, 5: 1, 6: -2})
        orig = self.root / "xy.cbf"
        orig.write_text(emit_cbf(base))
        cbf = self.root / (name + ".cbf")
        cbf.write_text(emit_cbf(variant))
        point = self.root / "dump"
        h = 1 / math.sqrt(2)  # Dump encodes QR heads in ordinary SOC coordinates.
        point.write_text(dump((2, 3), (-2, -1), (2, 3, 5 * h, -h, 1, 0, 2, 1, 0),
                              (0, 0, 0, 0, 0, 2, 0, 0, 1), obj=8))
        result = verify_certificate(cbf, point, status="Optimal", objective=8,
                                    eps=1e-6, original=orig, **transform)
        self.assertTrue(result["verified"], result)
        self.assertEqual(result["metrics"]["original"]["equality_dual_rel"], 0.)
        # This changes neither feasibility nor the optimum, only the claimed map.
        base.b_coord[2] = 0.5
        orig.write_text(emit_cbf(base))
        result = verify_certificate(cbf, point, status="Optimal", objective=8,
                                    eps=1e-6, original=orig, **transform)
        self.assertFalse(result["verified"])


if __name__ == "__main__":
    unittest.main()
