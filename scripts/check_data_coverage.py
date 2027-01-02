#!/usr/bin/env python3
"""Verify baseline CSV vs actual data directory consistency.

Separated diagnostic states:
  - ok             : valid matched files cover all required manifest rows.
  - opt-gap:N      : optional external rows (``SS_*``, SuiteSparse) absent;
                     warn-only (exit 0) and kept separate from required gaps
                     and detector staleness.
  - MISSING_DIR    : data directory absent (exit 1 when explicitly selected via
                     ``--dataset``; noted in full sweep for partial checkouts).
  - EMPTY_DIR      : directory exists with 0 non-ignored files for a dataset
                     that expects >= 1 file and has no CSV to report CSV_GAP.
  - CSV_GAP:N      : required CSV row has no matching valid data file (exit 1).
  - MISSING_CSV    : configured baseline CSV is missing on disk (exit 1).
  - DUPLICATE_ID:N : multiple matched files share the same problem stem (exit 1).
  - MANIFEST_DUP:N : duplicate problem_name rows inside baseline CSV (exit 1).
  - NO_REF:N       : matched data file absent from CSV (exit 1 only with --strict).
  - DETECTOR_STALE : directory contains non-ignored files, yet 0 match the
                     configured extension whitelist (exit 3; never silent 0).
  - READ_ERROR     : directory I/O failure or broken symlinks detected (exit 3).

Exit codes:
  0 = all checks pass (optional ``opt-gap`` is warn-only)
  1 = missing data, manifest mismatch, duplicate ID, unknown --dataset, or --strict no_ref
  3 = detector staleness (DETECTOR_STALE) or read error (READ_ERROR)

Usage:
    python3 scripts/check_data_coverage.py [--repo-root DIR] [--strict] [--dataset NAME ...]

Optional-row detection: rows whose ``problem_name`` starts with ``SS_`` are
treated as optional (SuiteSparse problems added by ``setup_extra_benches.sh``
without ``--no-suitesparse``). Prefix-based detection is regen-stable across
tools that emit only 3 CSV columns.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

IGNORED_FILENAMES = frozenset({"Highs.log"})
COMPRESSED_EXTS = frozenset({".gz", ".bz2", ".xz", ".zip", ".zst"})

EXIT_OK = 0
EXIT_DATA_OR_MANIFEST = 1
EXIT_DETECTOR_OR_IO = 3


class Dataset(NamedTuple):
    name: str
    csv_path: str | None
    exts: list[str]
    origin: str
    extra_csv_path: str | None = None
    min_required: int = 1
    group: str = "other"
    csv_problem_types: tuple[str, ...] | None = None
    extra_csv_problem_types: tuple[str, ...] | None = None


# Explicit single-source-of-truth suite catalog aligned with generators/downloaders.
# origin: "official" | "official_gen" | "synthetic"
DATASETS: list[Dataset] = [
    Dataset("cblib_socp", "data/baseline_objectives/cblib_socp.csv",
            [".cbf"], "official", min_required=22, group="conic"),
    # QP official
    Dataset("maros_meszaros", "data/baseline_objectives/maros_meszaros.csv",
            [".QPS"], "official", min_required=138, group="qp"),
    Dataset("qplib", "data/baseline_objectives/qplib.csv",
            [".qplib"], "official",
            extra_csv_path="data/baseline_objectives/qplib_qcqp.csv",
            min_required=41, group="qp",
            extra_csv_problem_types=("CCQ", "DCQ")),
    Dataset("qplib_nonconvex_official", "data/baseline_objectives/qplib_nonconvex_official.csv",
            [".qplib"], "official", min_required=4, group="qp"),
    Dataset("qplib_unsupported", "data/baseline_objectives/qplib_qcqp.csv",
            [".qplib"], "official", min_required=6, group="qp",
            csv_problem_types=("QCQ",)),
    # QP official-derived (osqp_bench.csv: 30 required OSQP_* + 32 optional SS_*)
    Dataset("osqp_bench", "data/baseline_objectives/osqp_bench.csv",
            [".qps"], "official_gen", min_required=30, group="qp"),
    Dataset("mpc_qp", "data/baseline_objectives/mpc_qp.csv",
            [".qps"], "official_gen", min_required=64, group="qp"),
    # QP synthetic
    Dataset("osqp_bench_extra", None,
            [".qps"], "synthetic", min_required=238, group="qp"),
    Dataset("osqp_bench_illscaled", None,
            [".qps"], "synthetic", min_required=126, group="qp"),
    Dataset("qp_dense_a", None,
            [".qplib"], "synthetic", min_required=8, group="qp"),
    Dataset("qplib_nonconvex", "data/baseline_objectives/qplib_nonconvex_synthetic.csv",
            [".qplib"], "synthetic", min_required=45, group="qp"),
    Dataset("qp_infeasible", "data/baseline_objectives/qp_infeasible.csv",
            [".qplib"], "synthetic", min_required=12, group="qp"),
    Dataset("qp_unbounded", "data/baseline_objectives/qp_unbounded.csv",
            [".qplib"], "synthetic", min_required=9, group="qp"),
    # LP official (emps converts Netlib/Plato to .QPS; legacy .mps/.lp/.SIF also accepted)
    Dataset("lp_problems", "data/baseline_objectives/netlib_lp.csv",
            [".QPS", ".mps", ".lp", ".SIF"], "official", min_required=109, group="lp"),
    Dataset("lp_problems_infeas", "data/baseline_objectives/netlib_lp_infeas.csv",
            [".QPS", ".mps", ".lp", ".SIF"], "official", min_required=29, group="lp"),
    Dataset("lp_problems_canary", "data/baseline_objectives/netlib_lp_canary.csv",
            [".QPS", ".mps", ".lp", ".SIF"], "official", min_required=27, group="lp"),
    Dataset("lp_problems_extra", None,
            [".QPS", ".mps", ".lp"], "official", min_required=4, group="lp"),
    Dataset("lp_problems_hard", None,
            [".QPS", ".mps", ".lp"], "official", min_required=53, group="lp"),
    Dataset("lp_problems_unbounded", "data/baseline_objectives/lp_problems_unbounded.csv",
            [".QPS", ".mps", ".lp"], "synthetic", min_required=12, group="lp"),
    # MIP
    Dataset("miplib_small", None,
            [".mps"], "official", min_required=20, group="mip"),
    Dataset("miplib_2017", None,
            [".mps"], "official", min_required=1, group="miplib-ext"),
]


@dataclass
class ScanResult:
    matched_stems: set[str]
    duplicate_stems: dict[str, list[str]]
    unmatched_files: list[str]
    seen_unmatched_exts: list[str]
    broken_symlinks: list[str]


def read_csv_rows(
    csv_path: Path,
    allowed_problem_types: tuple[str, ...] | None = None,
) -> list[tuple[str, bool]]:
    """Return (problem_name, is_optional) for each matching data row in the CSV."""
    rows: list[tuple[str, bool]] = []
    if not csv_path.exists():
        return rows
    type_col: int | None = None
    for line in csv_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [col.strip() for col in line.split(",")]
        if parts[0] == "problem_name":
            if "problem_type" in parts:
                type_col = parts.index("problem_type")
            continue
        if (
            allowed_problem_types is not None
            and type_col is not None
            and type_col < len(parts)
            and parts[type_col] not in allowed_problem_types
        ):
            continue
        name = parts[0]
        rows.append((name, name.startswith("SS_")))
    return rows


def scan_data_dir(data_dir: Path, extensions: list[str] | None) -> ScanResult:
    """Scan *data_dir* separating matched files, duplicates, unmatched files, and broken symlinks."""
    stem_to_files: dict[str, list[str]] = defaultdict(list)
    unmatched: list[str] = []
    unmatched_exts: set[str] = set()
    broken_symlinks: list[str] = []

    if not data_dir.is_dir():
        return ScanResult(set(), {}, [], [], [])

    for entry in sorted(data_dir.iterdir(), key=lambda p: p.name):
        if entry.name.startswith(".") or entry.name in IGNORED_FILENAMES:
            continue
        if entry.is_symlink() and not entry.exists():
            broken_symlinks.append(entry.name)
            continue
        if not entry.is_file():
            continue
        if extensions is None or entry.suffix in extensions:
            stem_to_files[entry.stem].append(entry.name)
        else:
            unmatched.append(entry.name)
            unmatched_exts.add(entry.suffix or "<no-ext>")

    duplicates = {s: sorted(fs) for s, fs in stem_to_files.items() if len(fs) > 1}
    return ScanResult(
        matched_stems=set(stem_to_files.keys()),
        duplicate_stems=duplicates,
        unmatched_files=unmatched,
        seen_unmatched_exts=sorted(unmatched_exts),
        broken_symlinks=broken_symlinks,
    )


def data_files(data_dir: Path, extensions: list[str] | None) -> set[str]:
    """Return stems of matched data files (excluding Highs.log and hidden files)."""
    return scan_data_dir(data_dir, extensions).matched_stems


def _evaluate_dataset(
    ds: Dataset,
    root: Path,
    *,
    explicitly_selected: bool,
    strict: bool,
) -> tuple[dict, int]:
    """Inspect a single dataset and return (row_dict, exit_code)."""
    data_dir = root / "data" / ds.name
    csv_path = root / ds.csv_path if ds.csv_path else None
    extra_csv_path = root / ds.extra_csv_path if ds.extra_csv_path else None

    if not data_dir.is_dir():
        row = {
            "dataset": ds.name,
            "origin": ds.origin,
            "files": 0,
            "csv_rows": 0,
            "no_ref": 0,
            "csv_gap": 0,
            "opt_gap": 0,
            "status": "MISSING_DIR",
        }
        if explicitly_selected:
            print(f"[MISSING_DIR] {ds.name}: explicitly selected but {data_dir} does not exist")
            return row, EXIT_DATA_OR_MANIFEST
        return row, EXIT_OK

    if csv_path and not csv_path.is_file():
        print(f"[MISSING_CSV] {ds.name}: {csv_path} does not exist")
        row = {
            "dataset": ds.name,
            "origin": ds.origin,
            "files": 0,
            "csv_rows": 0,
            "no_ref": 0,
            "csv_gap": 0,
            "opt_gap": 0,
            "status": "MISSING_CSV",
        }
        return row, EXIT_DATA_OR_MANIFEST

    try:
        scan = scan_data_dir(data_dir, ds.exts)
    except OSError as exc:
        print(f"[READ_ERROR] {ds.name}: {exc}", file=sys.stderr)
        row = {
            "dataset": ds.name,
            "origin": ds.origin,
            "files": 0,
            "csv_rows": 0,
            "no_ref": 0,
            "csv_gap": 0,
            "opt_gap": 0,
            "status": "READ_ERROR",
        }
        return row, EXIT_DETECTOR_OR_IO

    csv_row_list = (
        read_csv_rows(csv_path, ds.csv_problem_types) if csv_path else []
    )
    if extra_csv_path and extra_csv_path.is_file():
        csv_row_list = csv_row_list + read_csv_rows(
            extra_csv_path, ds.extra_csv_problem_types
        )

    name_counts: dict[str, int] = defaultdict(int)
    for name, _ in csv_row_list:
        name_counts[name] += 1
    manifest_dups = sorted(n for n, c in name_counts.items() if c > 1)

    csv_all_names = {name for name, _ in csv_row_list}
    csv_required = {name for name, opt in csv_row_list if not opt}
    csv_optional = {name for name, opt in csv_row_list if opt}

    all_files = scan.matched_stems
    no_ref = all_files - csv_all_names
    csv_gap = csv_required - all_files
    opt_gap = csv_optional - all_files

    status_parts: list[str] = []
    rc = EXIT_OK

    if scan.broken_symlinks:
        status_parts.append(f"READ_ERROR:broken_symlink({len(scan.broken_symlinks)})")
        rc = EXIT_DETECTOR_OR_IO

    detector_stale = len(all_files) == 0 and len(scan.unmatched_files) > 0
    if detector_stale:
        status_parts.append(f"DETECTOR_STALE:{len(scan.unmatched_files)}")
        rc = EXIT_DETECTOR_OR_IO

    if scan.duplicate_stems:
        status_parts.append(f"DUPLICATE_ID:{len(scan.duplicate_stems)}")
        rc = max(rc, EXIT_DATA_OR_MANIFEST)

    if manifest_dups:
        status_parts.append(f"MANIFEST_DUP:{len(manifest_dups)}")
        rc = max(rc, EXIT_DATA_OR_MANIFEST)

    if csv_gap:
        status_parts.append(f"CSV_GAP:{len(csv_gap)}")
        rc = max(rc, EXIT_DATA_OR_MANIFEST)

    if not detector_stale and not scan.broken_symlinks and len(all_files) == 0:
        if csv_path is None and ds.min_required > 0:
            status_parts.append("EMPTY_DIR")
            rc = max(rc, EXIT_DATA_OR_MANIFEST)

    if opt_gap:
        status_parts.append(f"opt-gap:{len(opt_gap)}")

    if no_ref and strict:
        status_parts.append(f"NO_REF:{len(no_ref)}")
        rc = max(rc, EXIT_DATA_OR_MANIFEST)

    status = " ".join(status_parts) if status_parts else "ok"
    row = {
        "dataset": ds.name,
        "origin": ds.origin,
        "files": len(all_files),
        "csv_rows": len(csv_row_list),
        "no_ref": len(no_ref),
        "csv_gap": len(csv_gap),
        "opt_gap": len(opt_gap),
        "status": status,
        "no_ref_names": sorted(no_ref),
        "csv_gap_names": sorted(csv_gap),
        "opt_gap_names": sorted(opt_gap),
        "duplicate_stems": scan.duplicate_stems,
        "manifest_dups": manifest_dups,
        "broken_symlinks": scan.broken_symlinks,
        "detector_stale": detector_stale,
        "unmatched_count": len(scan.unmatched_files),
        "seen_unmatched_exts": scan.seen_unmatched_exts,
        "expected_exts": ds.exts,
    }
    return row, rc


def _print_details(rows: list[dict], *, strict: bool) -> None:
    for r in rows:
        if r.get("detector_stale"):
            seen = r["seen_unmatched_exts"]
            compressed_seen = [e for e in seen if e in COMPRESSED_EXTS]
            extra = (
                f" (compressed files {compressed_seen} are not supported directly by otspot-io)"
                if compressed_seen else ""
            )
            print(
                f"\n[DETECTOR_STALE] {r['dataset']}: {r['unmatched_count']} file(s) present "
                f"but 0 matched expected extensions {r['expected_exts']} (seen: {seen}){extra}"
            )
        if r.get("broken_symlinks"):
            print(f"\n[READ_ERROR] {r['dataset']}: broken symlink(s): {r['broken_symlinks'][:20]}")
        if r.get("duplicate_stems"):
            print(f"\n[DUPLICATE_ID] {r['dataset']}: duplicate problem stems ({len(r['duplicate_stems'])}):")
            for stem, files in sorted(r["duplicate_stems"].items())[:20]:
                print(f"  {stem}: {files}")
        if r.get("manifest_dups"):
            print(f"\n[MANIFEST_DUP] {r['dataset']}: duplicate CSV rows: {r['manifest_dups'][:20]}")
        if r.get("csv_gap_names"):
            print(f"\n[CSV_GAP] {r['dataset']}: in CSV but not in dir ({len(r['csv_gap_names'])} files):")
            for n in r["csv_gap_names"]:
                print(f"  {n}")
        if r.get("opt_gap_names"):
            print(f"\n[opt-gap] {r['dataset']}: optional CSV rows with no data file ({len(r['opt_gap_names'])} files):")
            for n in r["opt_gap_names"][:20]:
                print(f"  {n}")
            if len(r["opt_gap_names"]) > 20:
                print(f"  ... ({len(r['opt_gap_names']) - 20} more)")
        if r.get("no_ref_names") and (strict or r.get("csv_gap_names")):
            print(f"\n[no_ref] {r['dataset']}: in dir but not in CSV ({len(r['no_ref_names'])} files):")
            for n in sorted(r["no_ref_names"])[:20]:
                print(f"  {n}")
            if len(r["no_ref_names"]) > 20:
                print(f"  ... ({len(r['no_ref_names']) - 20} more)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--repo-root", default=None,
                        help="Repo root directory (default: parent of scripts/)")
    parser.add_argument("--strict", action="store_true",
                        help="Exit 1 if any no_ref data files exist")
    parser.add_argument(
        "--dataset", action="append", default=None, metavar="NAME",
        help="only check these datasets (repeatable). Unknown names and missing "
             "dirs/CSVs of selected datasets fail closed.",
    )
    args = parser.parse_args(argv)

    root = Path(args.repo_root).resolve() if args.repo_root else Path(__file__).resolve().parent.parent

    datasets = DATASETS
    if args.dataset:
        known = {ds.name for ds in DATASETS}
        unknown = sorted(set(args.dataset) - known)
        if unknown:
            print(f"unknown --dataset: {unknown}; known: {sorted(known)}")
            return EXIT_DATA_OR_MANIFEST
        selected = set(args.dataset)
        datasets = [ds for ds in DATASETS if ds.name in selected]

    overall_rc = EXIT_OK
    rows: list[dict] = []
    for ds in datasets:
        row, rc = _evaluate_dataset(
            ds, root, explicitly_selected=bool(args.dataset), strict=args.strict
        )
        rows.append(row)
        if rc == EXIT_DETECTOR_OR_IO:
            overall_rc = EXIT_DETECTOR_OR_IO
        elif rc != EXIT_OK and overall_rc != EXIT_DETECTOR_OR_IO:
            overall_rc = rc

    col_w = [max(len(r["dataset"]) for r in rows) + 2, 14, 5, 7, 9, 7, 7, 26]
    header = ["dataset", "origin", "files", "csv_rows", "no_ref", "csv_gap", "opt_gap", "status"]
    sep = "  ".join("-" * w for w in col_w)
    fmt = "  ".join(f"{{:<{w}}}" for w in col_w)
    print(fmt.format(*header))
    print(sep)
    for r in rows:
        print(fmt.format(
            r["dataset"], r["origin"], r["files"], r["csv_rows"],
            r["no_ref"], r["csv_gap"], r["opt_gap"], r["status"],
        ))

    _print_details(rows, strict=args.strict)

    print()
    if overall_rc == EXIT_OK:
        print("[check_data_coverage] all checks passed")
    elif overall_rc == EXIT_DETECTOR_OR_IO:
        print("[check_data_coverage] DETECTOR/IO ERROR — see DETECTOR_STALE / READ_ERROR above", file=sys.stderr)
    else:
        print("[check_data_coverage] FAILED — see entries above", file=sys.stderr)
    return overall_rc


if __name__ == "__main__":
    sys.exit(main())
