"""Sentinel tests for scripts/check_data_coverage.py.

Covers the four core branches of optional-row handling:
  1. required row + file present  → ok (exit 0)
  2. required row + file absent   → CSV_GAP (exit 1)
  3. optional row + file present  → ok (exit 0)
  4. optional row + file absent   → opt-gap (exit 0, warning only)
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path


SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_data_coverage.py"
SENTINEL_CSV_HEADER = "problem_name,optimal_obj,source,optional?\n"


def _build_repo(tmp: Path, csv_content: str, data_stems: list[str]) -> Path:
    """Create a minimal fake repo under *tmp*.

    Layout:
      <tmp>/scripts/               (empty, satisfies parent-of-script heuristic)
      <tmp>/data/osqp_bench/       (populated with .qps stubs)
      <tmp>/data/baseline_objectives/osqp_bench.csv
    """
    scripts_dir = tmp / "scripts"
    scripts_dir.mkdir()

    data_dir = tmp / "data" / "osqp_bench"
    data_dir.mkdir(parents=True)
    for stem in data_stems:
        (data_dir / f"{stem}.qps").write_text("")

    baseline_dir = tmp / "data" / "baseline_objectives"
    baseline_dir.mkdir(parents=True)
    (baseline_dir / "osqp_bench.csv").write_text(csv_content)
    return tmp


def _run(repo_root: Path, strict: bool = False) -> tuple[int, str]:
    cmd = [sys.executable, str(SCRIPT), "--repo-root", str(repo_root)]
    if strict:
        cmd.append("--strict")
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode, result.stdout + result.stderr


def test_required_present_ok():
    """required row + file present → ok, exit 0."""
    csv = SENTINEL_CSV_HEADER + "OSQP_TEST_A,1.0,source\n"
    with tempfile.TemporaryDirectory() as td:
        repo = _build_repo(Path(td), csv, ["OSQP_TEST_A"])
        code, out = _run(repo)
    assert code == 0, f"Expected exit 0, got {code}.\nOutput:\n{out}"
    assert "CSV_GAP" not in out


def test_required_absent_csv_gap():
    """required row + file absent → CSV_GAP, exit 1."""
    csv = SENTINEL_CSV_HEADER + "OSQP_MISSING,1.0,source\n"
    with tempfile.TemporaryDirectory() as td:
        repo = _build_repo(Path(td), csv, [])
        code, out = _run(repo)
    assert code == 1, f"Expected exit 1, got {code}.\nOutput:\n{out}"
    assert "CSV_GAP" in out


def test_optional_present_ok():
    """optional row (optional?=*) + file present → ok, exit 0."""
    csv = SENTINEL_CSV_HEADER + "SS_TEST_A,1.0,source,*\n"
    with tempfile.TemporaryDirectory() as td:
        repo = _build_repo(Path(td), csv, ["SS_TEST_A"])
        code, out = _run(repo)
    assert code == 0, f"Expected exit 0, got {code}.\nOutput:\n{out}"
    assert "CSV_GAP" not in out
    assert "opt-gap" not in out


def test_optional_absent_warn_only():
    """optional row + file absent → opt-gap warning, exit 0."""
    csv = SENTINEL_CSV_HEADER + "SS_MISSING,1.0,source,*\n"
    with tempfile.TemporaryDirectory() as td:
        repo = _build_repo(Path(td), csv, [])
        code, out = _run(repo)
    assert code == 0, f"Expected exit 0, got {code}.\nOutput:\n{out}"
    assert "opt-gap" in out
    assert "CSV_GAP" not in out


def _build_qplib_repo(tmp: Path, qplib_csv: str, qcqp_csv: str, data_stems: list[str]) -> Path:
    """Fake repo with the "qplib" dataset's extra_csv_path wiring (PR #25 review):

      <tmp>/data/qplib/                       (.qplib stubs)
      <tmp>/data/baseline_objectives/qplib.csv
      <tmp>/data/baseline_objectives/qplib_qcqp.csv
    """
    (tmp / "scripts").mkdir()
    data_dir = tmp / "data" / "qplib"
    data_dir.mkdir(parents=True)
    for stem in data_stems:
        (data_dir / f"{stem}.qplib").write_text("")

    baseline_dir = tmp / "data" / "baseline_objectives"
    baseline_dir.mkdir(parents=True)
    (baseline_dir / "qplib.csv").write_text(qplib_csv)
    (baseline_dir / "qplib_qcqp.csv").write_text(qcqp_csv)
    return tmp


_QPLIB_CSV = "problem_name,optimal_obj,source\nQPLIB_10034,-1.0,src\n"
_QCQP_CSV = (
    "problem_name,optimal_obj,problem_type,objsense,source\n"
    "QPLIB_2546,-8668213.409,CCQ,minimize,qplib_official\n"
)


def test_qplib_qcqp_extra_csv_merged_into_coverage():
    """`qplib_qcqp.csv` rows must count toward `qplib` coverage, not `no_ref`.

    `QPLIB_2546` is listed only in `qplib_qcqp.csv`, never in `qplib.csv`; the
    `Dataset("qplib", ...).extra_csv_path` wiring must merge it in so its
    `.qplib` file isn't flagged `no_ref` under `--strict` (the QCQP-route
    obj-regression blind spot this closes -- PR #25 review).

    Sentinel: dropping `extra_csv_path` from the `qplib` `Dataset` entry (or
    the merge in `main()`) makes the `--strict` assertion below FAIL:
    `QPLIB_2546` would show up as `no_ref` (present in `data/qplib`, absent
    from the csv `read_csv_rows` actually reads).
    """
    with tempfile.TemporaryDirectory() as td:
        repo = _build_qplib_repo(Path(td), _QPLIB_CSV, _QCQP_CSV, ["QPLIB_10034", "QPLIB_2546"])
        code, out = _run(repo)
        assert code == 0, f"Expected exit 0, got {code}.\nOutput:\n{out}"
        assert "CSV_GAP" not in out

        code_strict, out_strict = _run(repo, strict=True)
    assert code_strict == 0, f"Expected exit 0 under --strict, got {code_strict}.\nOutput:\n{out_strict}"
    assert "NO_REF" not in out_strict, out_strict


def test_qplib_qcqp_row_without_file_is_still_csv_gap():
    """A `qplib_qcqp.csv` row with no matching `.qplib` file must still CSV_GAP.

    Confirms the merge adds rows for coverage checking rather than
    unconditionally suppressing gaps.
    """
    with tempfile.TemporaryDirectory() as td:
        # QPLIB_2546 listed in qplib_qcqp.csv but no .qplib file created for it.
        repo = _build_qplib_repo(Path(td), _QPLIB_CSV, _QCQP_CSV, ["QPLIB_10034"])
        code, out = _run(repo)
    assert code == 1, f"Expected exit 1 (CSV_GAP), got {code}.\nOutput:\n{out}"
    assert "CSV_GAP" in out
    assert "QPLIB_2546" in out


def _run_ds(repo_root: Path, *datasets: str) -> tuple[int, str]:
    cmd = [sys.executable, str(SCRIPT), "--repo-root", str(repo_root)]
    for d in datasets:
        cmd += ["--dataset", d]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode, result.stdout + result.stderr


def test_dataset_scoped_clean_dir_ok():
    """限定指定 + gap なし dir → 緑。限定時も CSV↔dir 突合は従来どおり走る。"""
    csv = SENTINEL_CSV_HEADER + "OSQP_TEST_A,1.0,source\n"
    with tempfile.TemporaryDirectory() as td:
        repo = _build_repo(Path(td), csv, ["OSQP_TEST_A"])
        code, out = _run_ds(repo, "osqp_bench")
    assert code == 0, f"Expected exit 0, got {code}.\nOutput:\n{out}"
    assert "osqp_bench" in out


def test_dataset_scoped_gap_fails():
    csv = SENTINEL_CSV_HEADER + "OSQP_TEST_A,1.0,source\nOSQP_TEST_B,1.0,source\n"
    with tempfile.TemporaryDirectory() as td:
        repo = _build_repo(Path(td), csv, ["OSQP_TEST_A"])
        code, out = _run_ds(repo, "osqp_bench")
    assert code == 1, f"Expected exit 1, got {code}.\nOutput:\n{out}"
    assert "CSV_GAP" in out


def test_dataset_selection_ignores_other_dataset_gaps():
    """限定=対象選択: 対象外の gap は赤にしない (フル実行なら赤になる)。"""
    csv = SENTINEL_CSV_HEADER + "OSQP_TEST_A,1.0,source\n"
    with tempfile.TemporaryDirectory() as td:
        repo = _build_repo(Path(td), csv, ["OSQP_TEST_A"])
        other = repo / "data" / "lp_problems_infeas"
        other.mkdir()
        (other / "straysolve.mps").write_text("")
        (repo / "data" / "baseline_objectives" / "netlib_lp_infeas.csv").write_text(
            SENTINEL_CSV_HEADER + "GHOST_LP,1.0,source\n")
        full_code, full_out = _run(repo)
        assert full_code == 1, f"full sweep should be red.\nOutput:\n{full_out}"
        code, out = _run_ds(repo, "osqp_bench")
    assert code == 0, f"scoped run should be green.\nOutput:\n{out}"


def test_dataset_unknown_name_fails_closed():
    csv = SENTINEL_CSV_HEADER + "OSQP_TEST_A,1.0,source\n"
    with tempfile.TemporaryDirectory() as td:
        repo = _build_repo(Path(td), csv, ["OSQP_TEST_A"])
        code, out = _run_ds(repo, "no_such_dataset")
    assert code == 1, f"unknown dataset must fail closed, got {code}.\nOutput:\n{out}"
    assert "unknown --dataset" in out


def test_dataset_scoped_missing_dir_fails():
    """明示選択した dataset の dir 欠落は MISSING_DIR 許容ではなく赤。"""
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td) / "repo"
        (repo / "scripts").mkdir(parents=True)
        (repo / "data" / "baseline_objectives").mkdir(parents=True)
        code, out = _run_ds(repo, "osqp_bench")
    assert code == 1, f"missing dir for selected dataset must fail, got {code}.\nOutput:\n{out}"
    assert "MISSING_DIR" in out


def test_dataset_scoped_missing_csv_fails():
    csv = SENTINEL_CSV_HEADER + "OSQP_TEST_A,1.0,source\n"
    with tempfile.TemporaryDirectory() as td:
        repo = _build_repo(Path(td), csv, ["OSQP_TEST_A"])
        (repo / "data" / "baseline_objectives" / "osqp_bench.csv").unlink()
        code, out = _run_ds(repo, "osqp_bench")
    assert code == 1, f"missing CSV for selected dataset must fail, got {code}.\nOutput:\n{out}"
    assert "MISSING_CSV" in out




def _make_empty_repo(tmp: Path) -> Path:
    (tmp / "scripts").mkdir(parents=True, exist_ok=True)
    (tmp / "data" / "baseline_objectives").mkdir(parents=True, exist_ok=True)
    return tmp


def test_lp_suites_accept_qps_extension():
    """#64 sentinel: lp_problems/_infeas/_canary accept emps-converted .QPS files."""
    cases = [
        ("lp_problems", "netlib_lp.csv", "afiro"),
        ("lp_problems_infeas", "netlib_lp_infeas.csv", "bgdbg1"),
        ("lp_problems_canary", "netlib_lp_canary.csv", "afiro"),
    ]
    for ds_name, csv_name, stem in cases:
        with tempfile.TemporaryDirectory() as td:
            repo = _make_empty_repo(Path(td))
            d = repo / "data" / ds_name
            d.mkdir(parents=True)
            (d / f"{stem}.QPS").write_text("NAME TEST\nENDATA\n")
            (repo / "data" / "baseline_objectives" / csv_name).write_text(
                f"problem_name,optimal_obj,source\n{stem},0.0,netlib\n"
            )
            code, out = _run_ds(repo, ds_name)
        assert code == 0, f"{ds_name} with .QPS must pass, got {code}.\nOutput:\n{out}"
        assert "DETECTOR_STALE" not in out
        assert "CSV_GAP" not in out


def test_qp_infeasible_unbounded_accept_qplib_extension():
    """#64 sentinel: qp_infeasible and qp_unbounded accept .qplib generator output."""
    cases = [
        ("qp_infeasible", "qp_infeasible.csv", "qp_infeas_01"),
        ("qp_unbounded", "qp_unbounded.csv", "qp_unbdd_01"),
    ]
    for ds_name, csv_name, stem in cases:
        with tempfile.TemporaryDirectory() as td:
            repo = _make_empty_repo(Path(td))
            d = repo / "data" / ds_name
            d.mkdir(parents=True)
            (d / f"{stem}.qplib").write_text("TEST\nQCL\n")
            (repo / "data" / "baseline_objectives" / csv_name).write_text(
                f"problem_name,optimal_obj,source\n{stem},infeasible,synth\n"
            )
            code, out = _run_ds(repo, ds_name)
        assert code == 0, f"{ds_name} with .qplib must pass, got {code}.\nOutput:\n{out}"
        assert "DETECTOR_STALE" not in out


def test_detector_stale_unknown_and_compressed_formats_exit_3():
    """#64 sentinel: non-empty dir with 0 whitelist matches emits DETECTOR_STALE (exit 3)."""
    for fname in ("afiro.unknown", "afiro.mps.gz", "afiro.qps"):
        with tempfile.TemporaryDirectory() as td:
            repo = _make_empty_repo(Path(td))
            d = repo / "data" / "maros_meszaros"
            d.mkdir(parents=True)
            (d / fname).write_text("NAME AFIRO\nENDATA\n")
            (repo / "data" / "baseline_objectives" / "maros_meszaros.csv").write_text(
                "problem_name,optimal_obj,source\nAFIRO,0.0,maros\n"
            )
            code, out = _run_ds(repo, "maros_meszaros")
        assert code == 3, f"{fname}: expected exit 3 (DETECTOR_STALE), got {code}.\nOutput:\n{out}"
        assert "DETECTOR_STALE" in out


def test_empty_dir_no_csv_suite_fails():
    """#64 sentinel: empty dir for a suite without CSV and min_required > 0 emits EMPTY_DIR (exit 1)."""
    with tempfile.TemporaryDirectory() as td:
        repo = _make_empty_repo(Path(td))
        (repo / "data" / "osqp_bench_extra").mkdir(parents=True)
        code, out = _run_ds(repo, "osqp_bench_extra")
    assert code == 1, f"expected exit 1 (EMPTY_DIR), got {code}.\nOutput:\n{out}"
    assert "EMPTY_DIR" in out


def test_duplicate_id_across_extensions_fails():
    """#64 sentinel: two matched files sharing a stem emit DUPLICATE_ID (exit 1)."""
    with tempfile.TemporaryDirectory() as td:
        repo = _make_empty_repo(Path(td))
        d = repo / "data" / "lp_problems"
        d.mkdir(parents=True)
        (d / "afiro.QPS").write_text("NAME AFIRO\nENDATA\n")
        (d / "afiro.mps").write_text("NAME AFIRO\nENDATA\n")
        (repo / "data" / "baseline_objectives" / "netlib_lp.csv").write_text(
            "problem_name,optimal_obj,source\nafiro,-464.75,netlib\n"
        )
        code, out = _run_ds(repo, "lp_problems")
    assert code == 1, f"expected exit 1 (DUPLICATE_ID), got {code}.\nOutput:\n{out}"
    assert "DUPLICATE_ID" in out


def test_manifest_duplicate_row_fails():
    """#64 sentinel: duplicate problem_name rows in CSV emit MANIFEST_DUP (exit 1)."""
    csv = SENTINEL_CSV_HEADER + "OSQP_A,1.0,src\nOSQP_A,1.0,src\n"
    with tempfile.TemporaryDirectory() as td:
        repo = _build_repo(Path(td), csv, ["OSQP_A"])
        code, out = _run_ds(repo, "osqp_bench")
    assert code == 1, f"expected exit 1 (MANIFEST_DUP), got {code}.\nOutput:\n{out}"
    assert "MANIFEST_DUP" in out


def test_unrelated_files_not_counted_alongside_valid_data():
    """#64 sentinel: unrelated files (README.txt) do not inflate files count or strict no_ref."""
    csv = SENTINEL_CSV_HEADER + "OSQP_TEST_A,1.0,source\n"
    with tempfile.TemporaryDirectory() as td:
        repo = _build_repo(Path(td), csv, ["OSQP_TEST_A"])
        (repo / "data" / "osqp_bench" / "README.txt").write_text("notes")
        (repo / "data" / "osqp_bench" / "Highs.log").write_text("log")
        code, out = _run(repo, strict=True)
    assert code == 0, f"expected exit 0, got {code}.\nOutput:\n{out}"
    assert "NO_REF" not in out


def test_broken_symlink_emits_read_error_exit_3():
    """#64 sentinel: broken symlink (e.g. in lp_problems_canary) emits READ_ERROR (exit 3)."""
    with tempfile.TemporaryDirectory() as td:
        repo = _make_empty_repo(Path(td))
        d = repo / "data" / "lp_problems_canary"
        d.mkdir(parents=True)
        (d / "afiro.QPS").symlink_to("../lp_problems/does_not_exist.QPS")
        (repo / "data" / "baseline_objectives" / "netlib_lp_canary.csv").write_text(
            "problem_name,optimal_obj,source\nafiro,-464.75,netlib\n"
        )
        code, out = _run_ds(repo, "lp_problems_canary")
    assert code == 3, f"expected exit 3 (READ_ERROR), got {code}.\nOutput:\n{out}"
    assert "READ_ERROR" in out




def test_qplib_qcqp_qcq_rows_routed_to_qplib_unsupported():
    """CCQ/DCQ rows in qplib_qcqp.csv belong to qplib; QCQ rows belong to qplib_unsupported."""
    qcqp_csv = (
        "problem_name,optimal_obj,problem_type,objsense,source\n"
        "QPLIB_2546,-8668213.409,CCQ,minimize,qplib_official\n"
        "QPLIB_8585,5.38967212,DCQ,minimize,qplib_official\n"
        "QPLIB_1055,-33.03702314,QCQ,minimize,qplib_official\n"
    )
    with tempfile.TemporaryDirectory() as td:
        repo = _build_qplib_repo(
            Path(td),
            _QPLIB_CSV,
            qcqp_csv,
            ["QPLIB_10034", "QPLIB_2546", "QPLIB_8585"],
        )
        code, out = _run_ds(repo, "qplib")
        assert code == 0, f"Expected exit 0 for qplib without QCQ files, got {code}\n{out}"
        assert "CSV_GAP" not in out, out

        # qplib_unsupported must enforce the QCQ row when present
        unsup_dir = repo / "data" / "qplib_unsupported"
        unsup_dir.mkdir(parents=True)
        code_gap, out_gap = _run_ds(repo, "qplib_unsupported")
        assert code_gap == 1, f"Expected CSV_GAP for missing QCQ in qplib_unsupported, got {code_gap}\n{out_gap}"
        assert "QPLIB_1055" in out_gap, out_gap

        (unsup_dir / "QPLIB_1055.qplib").write_text("")
        code_ok, out_ok = _run_ds(repo, "qplib_unsupported")
        assert code_ok == 0, f"Expected exit 0 once QCQ file present, got {code_ok}\n{out_ok}"


if __name__ == "__main__":
    tests = [
        test_required_present_ok,
        test_required_absent_csv_gap,
        test_optional_present_ok,
        test_optional_absent_warn_only,
        test_qplib_qcqp_extra_csv_merged_into_coverage,
        test_qplib_qcqp_row_without_file_is_still_csv_gap,
        test_dataset_scoped_clean_dir_ok,
        test_dataset_scoped_gap_fails,
        test_dataset_selection_ignores_other_dataset_gaps,
        test_dataset_unknown_name_fails_closed,
        test_dataset_scoped_missing_dir_fails,
        test_dataset_scoped_missing_csv_fails,
        test_lp_suites_accept_qps_extension,
        test_qp_infeasible_unbounded_accept_qplib_extension,
        test_detector_stale_unknown_and_compressed_formats_exit_3,
        test_empty_dir_no_csv_suite_fails,
        test_duplicate_id_across_extensions_fails,
        test_manifest_duplicate_row_fails,
        test_unrelated_files_not_counted_alongside_valid_data,
        test_broken_symlink_emits_read_error_exit_3,
        test_qplib_qcqp_qcq_rows_routed_to_qplib_unsupported,
    ]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            print(f"FAIL  {t.__name__}: {e}")
            failed += 1
    sys.exit(failed)
