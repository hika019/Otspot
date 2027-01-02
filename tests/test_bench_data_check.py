"""Offline fixture sentinel tests for Issues #63, #64, and #65.

Covers (with zero network access):
  - #63 CLI contract for scripts/download_all_bench_data.sh:
      * --check (all suites present -> exit 0; partial repo -> exit 1)
      * --check <suite> / --check=<suite> / --check <group> (target ok -> exit 0
        even when unrelated suites are missing; target missing/partial/empty -> exit 1)
      * unknown suite / invalid args -> exit 2
      * detector stale / broken symlink propagation -> exit 3
      * osqp_bench: 30 required OSQP_* + 0 optional SS_* -> exit 0 (opt-gap warn-only);
        29 required -> exit 1
  - #65 Header smoke contract for scripts/lib/bench_header_smoke.py & download_all_bench_data.sh:
      * dcmulti-style multiple leading '*' comments + NAME -> PASS
      * leading blank lines + '*' comments + NAME -> PASS
      * CRLF line endings -> PASS (MPS & QPS)
      * QPS column-1 '$' comment before NAME -> PASS
      * MPS '$' line before NAME -> FAIL (MPS/QPS spec asymmetry)
      * QPS indented '$' before NAME -> FAIL (pang.QPS column-name rule)
      * missing NAME / HTML stub / indented NAME / NAMEFOO -> FAIL
      * empty file / comment-only file / gzip binary stream -> FAIL
      * valid header + corrupted middle line -> PASS header smoke (documents guarantee boundary)
      * full-directory sweep catches bad 2nd file (not hidden by head -1 sampling)
"""
from __future__ import annotations

import gzip
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DOWNLOAD_SH = REPO_ROOT / "scripts" / "download_all_bench_data.sh"
SMOKE_PY = REPO_ROOT / "scripts" / "lib" / "bench_header_smoke.py"
MAROS_SHA = REPO_ROOT / "scripts" / "maros_meszaros_qps.sha256"

VALID_MPS = "NAME          SAMPLE\nROWS\n N OBJ\nCOLUMNS\n    X1 OBJ 1.0\nENDATA\n"
VALID_QPS = "NAME          SAMPLE\nROWS\n N OBJ\nCOLUMNS\n    X1 OBJ 1.0\nQUADOBJ\n    X1 X1 2.0\nENDATA\n"
VALID_QPLIB = "TESTPROB\nQCL\nminimize\n1\n0\n"

DCMULTI_STYLE_MPS = (
    "*NAME:         dcmulti\n"
    "*ROWS:         290\n"
    "*COLUMNS:      548\n"
    "*SOURCE:       MIPLIB\n"
    "*\n"
    "NAME            dcmulti\n"
    "ROWS\n"
    "  N 1\n"
    "ENDATA\n"
)


def _run_sh(repo: Path, *args: str) -> tuple[int, str]:
    cmd = ["bash", str(DOWNLOAD_SH), "--repo-root", str(repo), *args]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res.returncode, res.stdout + res.stderr


def _run_smoke(fmt: str, directory: Path, *extra: str) -> tuple[int, str]:
    cmd = [sys.executable, str(SMOKE_PY), "--format", fmt, "--dir", str(directory), *extra]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res.returncode, res.stdout + res.stderr


def _write_csv(repo: Path, rel_csv: str, stems: list[str], extra_optional: list[str] | None = None) -> None:
    p = repo / rel_csv
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = ["problem_name,optimal_obj,source"]
    for s in stems:
        lines.append(f"{s},0.0,fixture")
    for s in extra_optional or []:
        lines.append(f"{s},0.0,suitesparse")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _populate_suite(
    repo: Path,
    suite: str,
    count: int,
    ext: str,
    content: str,
    *,
    prefix: str = "P",
    csv_rel: str | None = None,
    extra_optional: list[str] | None = None,
) -> list[str]:
    d = repo / "data" / suite
    d.mkdir(parents=True, exist_ok=True)
    stems = [f"{prefix}_{i:03d}" for i in range(1, count + 1)]
    for s in stems:
        (d / f"{s}{ext}").write_text(content, encoding="utf-8")
    if csv_rel:
        _write_csv(repo, csv_rel, stems, extra_optional=extra_optional)
    return stems


def _populate_maros_with_real_manifest(repo: Path) -> None:
    """Create a fake maros_meszaros dir whose sha256 matches a synthetic manifest copy.

    Since download_all_bench_data.sh reads $SCRIPT_DIR/maros_meszaros_qps.sha256,
    for full --check we create a temporary copy of scripts/ with a small synthetic
    manifest so full-suite tests run in milliseconds without needing 138 real files.
    """
    raise NotImplementedError("use _build_full_fixture_repo")


def _build_full_fixture_repo(tmp: Path) -> Path:
    """Build a self-contained copy of scripts/ + full fake data/ for all LP & QP suites."""
    scripts_dst = tmp / "scripts"
    (scripts_dst / "lib").mkdir(parents=True)
    for rel in (
        "scripts/download_all_bench_data.sh",
        "scripts/check_data_coverage.py",
        "scripts/lib/bench_header_smoke.py",
    ):
        (tmp / rel).write_text((REPO_ROOT / rel).read_text(encoding="utf-8"), encoding="utf-8")

    # LP suites
    _populate_suite(tmp, "lp_problems", 109, ".QPS", VALID_QPS, prefix="LP", csv_rel="data/baseline_objectives/netlib_lp.csv")
    _populate_suite(tmp, "lp_problems_infeas", 29, ".QPS", VALID_QPS, prefix="LPI", csv_rel="data/baseline_objectives/netlib_lp_infeas.csv")
    _populate_suite(tmp, "lp_problems_extra", 4, ".QPS", VALID_QPS, prefix="LPE")
    _populate_suite(tmp, "lp_problems_hard", 53, ".QPS", VALID_QPS, prefix="LPH")
    _populate_suite(tmp, "lp_problems_canary", 27, ".QPS", VALID_QPS, prefix="LPC", csv_rel="data/baseline_objectives/netlib_lp_canary.csv")
    _populate_suite(tmp, "lp_problems_unbounded", 12, ".QPS", VALID_QPS, prefix="LPU", csv_rel="data/baseline_objectives/lp_problems_unbounded.csv")

    # QP suites
    maros_dir = tmp / "data" / "maros_meszaros"
    maros_dir.mkdir(parents=True)
    maros_stems = ["AUG2D", "HS21"]
    sha_lines = ["# synthetic manifest for offline fixture test"]
    for s in maros_stems:
        fpath = maros_dir / f"{s}.QPS"
        fpath.write_text(VALID_QPS, encoding="utf-8")
        digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
        sha_lines.append(f"{digest}  {s}.QPS")
    (scripts_dst / "maros_meszaros_qps.sha256").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    _write_csv(tmp, "data/baseline_objectives/maros_meszaros.csv", maros_stems)

    _populate_suite(tmp, "mpc_qp", 64, ".qps", VALID_QPS, prefix="MPC", csv_rel="data/baseline_objectives/mpc_qp.csv")
    # osqp_bench: 30 required OSQP_* present, 32 optional SS_* absent -> opt-gap warn-only (exit 0)
    ss_opt = [f"SS_LASSO_{i:02d}" for i in range(1, 33)]
    _populate_suite(
        tmp, "osqp_bench", 30, ".qps", VALID_QPS,
        prefix="OSQP", csv_rel="data/baseline_objectives/osqp_bench.csv", extra_optional=ss_opt,
    )
    _populate_suite(tmp, "osqp_bench_extra", 238, ".qps", VALID_QPS, prefix="OSQPE")
    _populate_suite(tmp, "osqp_bench_illscaled", 126, ".qps", VALID_QPS, prefix="OSQPI")
    _populate_suite(tmp, "qp_dense_a", 8, ".qplib", VALID_QPLIB, prefix="QPD")
    _populate_suite(tmp, "qp_infeasible", 12, ".qplib", VALID_QPLIB, prefix="QPI", csv_rel="data/baseline_objectives/qp_infeasible.csv")
    _populate_suite(tmp, "qp_unbounded", 9, ".qplib", VALID_QPLIB, prefix="QPU", csv_rel="data/baseline_objectives/qp_unbounded.csv")
    _populate_suite(tmp, "qplib", 41, ".qplib", VALID_QPLIB, prefix="QPLIB", csv_rel="data/baseline_objectives/qplib.csv")
    _write_csv(tmp, "data/baseline_objectives/qplib_qcqp.csv", [])
    _populate_suite(tmp, "qplib_nonconvex", 45, ".qplib", VALID_QPLIB, prefix="QPN", csv_rel="data/baseline_objectives/qplib_nonconvex_synthetic.csv")
    _populate_suite(tmp, "qplib_nonconvex_official", 4, ".qplib", VALID_QPLIB, prefix="QPNO", csv_rel="data/baseline_objectives/qplib_nonconvex_official.csv")
    _populate_suite(tmp, "qplib_unsupported", 6, ".qplib", VALID_QPLIB, prefix="QPUU")
    return tmp


def _build_lp_qp_cblib_fixture_repo(tmp: Path) -> Path:
    _build_full_fixture_repo(tmp)
    _populate_suite(
        tmp, "cblib_socp", 22, ".cbf", "# CBF fixture\r\n\r\nVER\r\n2\r\n",
        prefix="CBF", csv_rel="data/baseline_objectives/cblib_socp.csv",
    )
    return tmp


# ---------------------------------------------------------------------------
# Scoped --check <suite> CLI contract tests
# ---------------------------------------------------------------------------

def _run_fixture_check(repo: Path, *args: str) -> tuple[int, str]:
    # Run next to the fixture's Maros manifest, which the script locates via SCRIPT_DIR.
    res = subprocess.run(
        ["bash", str(repo / "scripts" / "download_all_bench_data.sh"), "--check", *args],
        capture_output=True, text=True,
    )
    return res.returncode, res.stdout + res.stderr


def test_lp_and_qp_groups_pass_without_cblib_but_full_check_requires_it():
    with tempfile.TemporaryDirectory() as td:
        repo = _build_full_fixture_repo(Path(td))
        for group in ("lp", "qp"):
            code, out = _run_fixture_check(repo, group)
            assert code == 0, out
            assert f"[check:{group}] all ok" in out
        code, out = _run_fixture_check(repo)
        assert code == 1, out
        assert "[missing] data/cblib_socp" in out


def test_scoped_cblib_check_catches_corrupted_last_header():
    with tempfile.TemporaryDirectory() as td:
        repo = _build_lp_qp_cblib_fixture_repo(Path(td))
        path = repo / "data/cblib_socp/CBF_022.cbf"
        path.write_text("<html>404 Not Found</html>\n", encoding="utf-8")
        code, out = _run_fixture_check(repo, "cblib_socp")
        assert code == 1, out
        assert "[smoke-fail]" in out and path.name in out, out


def test_full_check_accepts_lp_qp_and_cblib_with_optional_osqp_gap():
    """Full --check passes (exit 0) when all LP, QP and conic suites are populated (even with SS_* opt-gap)."""
    with tempfile.TemporaryDirectory() as td:
        repo = _build_lp_qp_cblib_fixture_repo(Path(td))
        code, out = _run_fixture_check(repo)
    assert code == 0, f"expected exit 0, got {code}.\n{out}"
    assert "[check:all] all ok" in out
    assert "opt-gap:32" in out


def test_full_check_with_lp_qp_and_cblib_rejects_missing_qp_unbounded():
    """Full --check preserves strictness: missing one suite -> exit 1."""
    with tempfile.TemporaryDirectory() as td:
        repo = _build_lp_qp_cblib_fixture_repo(Path(td))
        for f in (repo / "data" / "qp_unbounded").iterdir():
            f.unlink()
        (repo / "data" / "qp_unbounded").rmdir()
        code, out = _run_fixture_check(repo)
    assert code == 1, f"expected exit 1, got {code}.\n{out}"
    assert "[missing] data/qp_unbounded" in out


def test_63_scoped_check_passes_on_partial_repo_while_full_fails():
    """--check <suite> passes (exit 0) when target is complete even if other suites are absent."""
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        _populate_suite(
            repo, "lp_problems_unbounded", 12, ".QPS", VALID_QPS,
            prefix="LPU", csv_rel="data/baseline_objectives/lp_problems_unbounded.csv",
        )
        full_rc, full_out = _run_sh(repo, "--check")
        assert full_rc == 1, f"full --check must fail on partial repo, got {full_rc}.\n{full_out}"

        scoped_rc, scoped_out = _run_sh(repo, "--check", "lp_problems_unbounded")
        assert scoped_rc == 0, f"scoped --check must pass, got {scoped_rc}.\n{scoped_out}"
        assert "[check:lp_problems_unbounded] all ok" in scoped_out

        eq_rc, eq_out = _run_sh(repo, "--check=lp_problems_unbounded")
        assert eq_rc == 0, f"--check=<suite> must pass, got {eq_rc}.\n{eq_out}"


def test_63_scoped_check_target_missing_or_empty_fails():
    """--check <suite> fails (exit 1) when target dir is missing or empty."""
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        (repo / "data").mkdir()
        rc_miss, out_miss = _run_sh(repo, "--check", "qp_dense_a")
        assert rc_miss == 1, f"missing target must exit 1, got {rc_miss}.\n{out_miss}"

        (repo / "data" / "qp_dense_a").mkdir()
        rc_empty, out_empty = _run_sh(repo, "--check", "qp_dense_a")
        assert rc_empty == 1, f"empty target must exit 1, got {rc_empty}.\n{out_empty}"
        assert "EMPTY_DIR" in out_empty


def test_63_unknown_suite_and_invalid_args_exit_2():
    """Unknown suite or invalid CLI flags must fail explicitly with exit 2."""
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        for args in (
            ("--check", "no_such_suite"),
            ("--check=no_such_suite",),
            ("--check=",),
            ("--unknown-flag",),
            ("--lp", "--qp"),
        ):
            rc, out = _run_sh(repo, *args)
            assert rc == 2, f"args={args}: expected exit 2, got {rc}.\n{out}"


def test_63_detector_stale_propagates_exit_3():
    """DETECTOR_STALE in check_data_coverage propagates exit 3 through download_all_bench_data.sh."""
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        d = repo / "data" / "qp_infeasible"
        d.mkdir(parents=True)
        for i in range(1, 13):
            (d / f"QPI_{i:02d}.npz").write_text("stale format")
        _write_csv(repo, "data/baseline_objectives/qp_infeasible.csv", [f"QPI_{i:02d}" for i in range(1, 13)])
        rc, out = _run_sh(repo, "--check", "qp_infeasible")
    assert rc == 3, f"DETECTOR_STALE must propagate exit 3, got {rc}.\n{out}"
    assert "DETECTOR_STALE" in out


def test_63_64_osqp_bench_optional_suitesparse_policy():
    """osqp_bench: 30 required OSQP_* + 0 SS_* -> exit 0; 29 required -> exit 1."""
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        ss_opt = [f"SS_LASSO_{i:02d}" for i in range(1, 33)]
        _populate_suite(
            repo, "osqp_bench", 30, ".qps", VALID_QPS,
            prefix="OSQP", csv_rel="data/baseline_objectives/osqp_bench.csv", extra_optional=ss_opt,
        )
        rc_ok, out_ok = _run_sh(repo, "--check", "osqp_bench")
        assert rc_ok == 0, f"30 required OSQP_* must pass, got {rc_ok}.\n{out_ok}"
        assert "opt-gap" in out_ok

        # Remove 1 required file -> must fail (exit 1)
        (repo / "data" / "osqp_bench" / "OSQP_030.qps").unlink()
        rc_fail, out_fail = _run_sh(repo, "--check", "osqp_bench")
        assert rc_fail == 1, f"29 required OSQP_* must fail, got {rc_fail}.\n{out_fail}"
        assert "CSV_GAP" in out_fail


# ---------------------------------------------------------------------------
# Header smoke & MPS vs QPS spec differences tests
# ---------------------------------------------------------------------------

def test_65_mps_leading_star_comments_and_blank_lines_pass():
    """#65 sentinel: dcmulti-style multiple '*' comments + blank lines before NAME pass."""
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "dcmulti.mps").write_text("\n\n" + DCMULTI_STYLE_MPS, encoding="utf-8")
        rc, out = _run_smoke("mps", d, "--require-nonempty")
    assert rc == 0, f"dcmulti-style MPS must pass, got {rc}.\n{out}"
    assert "1/1 mps headers ok" in out


def test_65_crlf_line_endings_pass_mps_and_qps():
    """#65 sentinel: CRLF line endings pass for both MPS and QPS."""
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "crlf.mps").write_bytes(DCMULTI_STYLE_MPS.replace("\n", "\r\n").encode("utf-8"))
        (d / "crlf.QPS").write_bytes(
            ("$ comment\r\n* star\r\n\r\n" + VALID_QPS).replace("\n", "\r\n").encode("utf-8")
        )
        rc_m, out_m = _run_smoke("mps", d, "--require-nonempty")
        rc_q, out_q = _run_smoke("qps", d, "--require-nonempty")
    assert rc_m == 0, f"CRLF MPS must pass, got {rc_m}.\n{out_m}"
    assert rc_q == 0, f"CRLF QPS must pass, got {rc_q}.\n{out_q}"


def test_65_mps_vs_qps_dollar_comment_asymmetry():
    """#65 sentinel: column-1 '$' is a comment in QPS (pass) but NOT in MPS (fail); indented '$' fails in QPS."""
    with tempfile.TemporaryDirectory() as td:
        d_qps = Path(td) / "qps_ok"
        d_qps.mkdir()
        (d_qps / "ok.QPS").write_text("$ IBM fixed-column comment\n" + VALID_QPS, encoding="utf-8")
        rc_qps_ok, out_qps_ok = _run_smoke("qps", d_qps, "--require-nonempty")
        assert rc_qps_ok == 0, f"QPS col-1 '$' must pass, got {rc_qps_ok}.\n{out_qps_ok}"

        d_qps_ind = Path(td) / "qps_indented_dollar"
        d_qps_ind.mkdir()
        (d_qps_ind / "bad.QPS").write_text(" $0AICCB not a comment\n" + VALID_QPS, encoding="utf-8")
        rc_qps_bad, out_qps_bad = _run_smoke("qps", d_qps_ind, "--require-nonempty")
        assert rc_qps_bad == 1, f"QPS indented '$' must fail, got {rc_qps_bad}.\n{out_qps_bad}"

        d_mps = Path(td) / "mps_dollar"
        d_mps.mkdir()
        (d_mps / "bad.mps").write_text("$ not a comment in mps/parser.rs\n" + VALID_MPS, encoding="utf-8")
        rc_mps_bad, out_mps_bad = _run_smoke("mps", d_mps, "--require-nonempty")
        assert rc_mps_bad == 1, f"MPS '$' before NAME must fail, got {rc_mps_bad}.\n{out_mps_bad}"


def test_65_invalid_headers_and_empty_and_gzip_fail():
    """#65 sentinel: missing NAME, indented NAME, NAMEFOO, HTML, empty, comment-only, gzip all fail."""
    bad_cases = {
        "missing_name.mps": b"ROWS\n N OBJ\nENDATA\n",
        "html_404.mps": b"<!DOCTYPE html><html>404</html>\n",
        "indented_name.mps": b"  NAME INDENTED\nROWS\nENDATA\n",
        "name_no_boundary.mps": b"NAMEFOO\nROWS\nENDATA\n",
        "empty.mps": b"",
        "comments_only.mps": b"* only comments\n* still comments\n\n",
        "gzip_bytes.mps": gzip.compress(VALID_MPS.encode("utf-8")),
    }
    for fname, payload in bad_cases.items():
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / fname).write_bytes(payload)
            rc, out = _run_smoke("mps", d, "--require-nonempty")
        assert rc == 1, f"{fname} must fail smoke, got {rc}.\n{out}"
        assert "[smoke-fail]" in out


def test_65_corrupted_middle_line_passes_header_smoke_boundary():
    """#65 boundary test: header smoke checks header only, not body lines (full parse is otspot-io's job)."""
    corrupted_body = (
        "* valid header comment\n"
        "NAME          BROKEN_BODY\n"
        "ROWS\n"
        " N OBJ\n"
        "COLUMNS\n"
        "    GARBAGE NOT_A_FLOAT_VALUE\n"
    )
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "broken_body.mps").write_text(corrupted_body, encoding="utf-8")
        rc, out = _run_smoke("mps", d, "--require-nonempty")
    assert rc == 0, f"header smoke must pass valid header regardless of body, got {rc}.\n{out}"


def test_65_full_sweep_catches_bad_second_file():
    """#65 sentinel: full-directory sweep catches invalid 2nd file (would pass under head -1 sampling)."""
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        d = repo / "data" / "miplib_small"
        d.mkdir(parents=True)
        for i in range(1, 20):
            (d / f"a_{i:02d}.mps").write_text(DCMULTI_STYLE_MPS, encoding="utf-8")
        # 20th file sorts last and has a corrupted header
        (d / "z_20_bad.mps").write_text("<html>404 Not Found</html>\n", encoding="utf-8")
        rc, out = _run_sh(repo, "--check", "miplib_small")
    assert rc == 1, f"bad 20th file must fail --check miplib_small, got {rc}.\n{out}"
    assert "z_20_bad.mps" in out
    assert "[smoke-fail]" in out


def test_65_miplib_small_all_commented_headers_pass_via_download_sh():
    """#63+#65 integration: 20 dcmulti-style .mps files pass --check miplib_small (exit 0)."""
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        d = repo / "data" / "miplib_small"
        d.mkdir(parents=True)
        for i in range(1, 21):
            (d / f"inst_{i:02d}.mps").write_text(DCMULTI_STYLE_MPS, encoding="utf-8")
        rc, out = _run_sh(repo, "--check", "miplib_small")
    assert rc == 0, f"20 dcmulti-style files must pass --check miplib_small, got {rc}.\n{out}"
    assert "20/20 mps headers ok" in out




def test_lp_suite_mps_files_are_header_smoked():
    """LP suites accepting .mps files must not bypass header smoke."""
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        stems = [f"UNBD_{i}" for i in range(12)]
        _write_csv(repo, "data/baseline_objectives/lp_problems_unbounded.csv", stems)
        lp_dir = repo / "data" / "lp_problems_unbounded"
        lp_dir.mkdir(parents=True, exist_ok=True)
        for stem in stems:
            (lp_dir / f"{stem}.mps").write_text("<html>404 Not Found</html>\n")
        code, out = _run_sh(repo, "--check", "lp_problems_unbounded")
    assert code == 1, f"Expected exit 1 for corrupted .mps in LP suite, got {code}\n{out}"
    assert "[smoke-fail]" in out, out


def test_qplib_header_record_ignores_plain_trailing_annotations():
    """QPLIB header smoke reads only the first token per record, ignoring trailing annotations."""
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "qplib"
        d.mkdir(parents=True, exist_ok=True)
        (d / "annotated.qplib").write_text(
            "plain_comment_fixture descriptive title here\n"
            "lcb   inline plain-text description\n"
            "minimize\n"
        )
        code, out = _run_smoke("qplib", d)
    assert code == 0, f"Expected exit 0 for annotated QPLIB header, got {code}\n{out}"
    assert "[smoke-ok]" in out, out


if __name__ == "__main__":
    tests = [
        test_full_check_accepts_lp_qp_and_cblib_with_optional_osqp_gap,
        test_lp_and_qp_groups_pass_without_cblib_but_full_check_requires_it,
        test_scoped_cblib_check_catches_corrupted_last_header,
        test_full_check_with_lp_qp_and_cblib_rejects_missing_qp_unbounded,
        test_63_scoped_check_passes_on_partial_repo_while_full_fails,
        test_63_scoped_check_target_missing_or_empty_fails,
        test_63_unknown_suite_and_invalid_args_exit_2,
        test_63_detector_stale_propagates_exit_3,
        test_63_64_osqp_bench_optional_suitesparse_policy,
        test_65_mps_leading_star_comments_and_blank_lines_pass,
        test_65_crlf_line_endings_pass_mps_and_qps,
        test_65_mps_vs_qps_dollar_comment_asymmetry,
        test_65_invalid_headers_and_empty_and_gzip_fail,
        test_65_corrupted_middle_line_passes_header_smoke_boundary,
        test_65_full_sweep_catches_bad_second_file,
        test_65_miplib_small_all_commented_headers_pass_via_download_sh,
        test_lp_suite_mps_files_are_header_smoked,
        test_qplib_header_record_ignores_plain_trailing_annotations,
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
