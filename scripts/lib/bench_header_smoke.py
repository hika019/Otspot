#!/usr/bin/env python3
"""Lightweight header-smoke checker for benchmark MPS / QPS / QPLIB / CBF files.

Scope & guarantee boundary:
  This script performs a fast **header smoke check** only (O(1) I/O per file,
  stopping as soon as the header card is verified). It catches empty files,
  truncated/HTML error stubs, binary/compressed files, missing or malformed
  headers, and leading non-comment garbage before the header.

  It does NOT prove full syntactic or semantic validity of the problem body
  (e.g. corrupted COLUMNS/RHS/QUADOBJ lines, missing ENDATA, or duplicate row
  names). For full parse verification, run the Rust parser in ``otspot-io``
  (e.g. ``cargo test`` or ``scripts/bench_parallel.sh``).

Format rules (aligned with ``otspot-io/src/{mps,qps,qplib,cbf}/parser.rs``):
  - ``mps``: skips blank lines and ``*`` comment lines (trimmed). Does NOT skip
    ``$`` lines (``mps/parser.rs`` treats ``$`` as non-comment). First
    non-comment, non-blank line must start at column 1 with ``NAME`` (token
    boundary: ``NAME`` alone or followed by whitespace, case-insensitive).
  - ``qps``: skips blank lines, ``*`` comment lines (trimmed), AND column-1
    ``$`` comment lines (``line.startswith('$')``; indented ``$`` is a data
    token per IBM fixed-column convention and ``pang.QPS``). First non-comment,
    non-blank line must start at column 1 with ``NAME`` (token boundary,
    case-insensitive).
  - ``qplib``: skips ``%`` and ``!`` comment lines, strips inline ``#``
    comments, and verifies token 1 (non-empty problem name) and token 2 (3-char
    ASCII alphabetic type code such as ``QCL`` / ``DCL`` / ``CCQ``).
  - ``cbf``: skips blank lines and ``#`` comment lines, then requires ``VER``
    as the first token.
  - All formats strip trailing ``\\r`` and ``\\n`` (CRLF-safe) and reject
    compressed/binary files (e.g. gzip magic ``\\x1f\\x8b`` or invalid UTF-8)
    because ``otspot-io`` reads plain text only.

Exit codes:
  0 = all matched files passed header smoke (or 0 files without --require-nonempty)
  1 = one or more files failed header smoke (or 0 files with --require-nonempty)
  2 = invalid CLI usage
  3 = I/O or directory read error
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_EXTS: dict[str, tuple[str, ...]] = {
    "mps": (".mps",),
    "qps": (".QPS", ".qps"),
    "qplib": (".qplib",),
    "cbf": (".cbf",),
}

GZIP_MAGIC = b"\x1f\x8b"


def _is_name_header(line: str) -> bool:
    """Return True if *line* is a column-1 NAME section header."""
    if not line or line[0] in (" ", "\t"):
        return False
    upper = line.upper()
    if upper == "NAME":
        return True
    return upper.startswith("NAME") and line[4] in (" ", "\t")


def _check_mps_or_qps_file(path: Path, *, allow_col1_dollar_comment: bool) -> str | None:
    """Return None on pass, or an error reason string on failure."""
    try:
        with path.open("rb") as fh:
            prefix = fh.read(2)
            if not prefix:
                return "empty file"
            if prefix == GZIP_MAGIC:
                return "compressed gzip stream (otspot-io requires uncompressed text)"
            fh.seek(0)
            for line_num, raw in enumerate(fh, start=1):
                try:
                    line = raw.decode("utf-8")
                except UnicodeDecodeError:
                    return f"line {line_num}: non-UTF-8 / binary content"
                line = line.rstrip("\r\n")
                trimmed = line.strip()
                if not trimmed or trimmed.startswith("*"):
                    continue
                if allow_col1_dollar_comment and line.startswith("$"):
                    continue
                if _is_name_header(line):
                    return None
                preview = trimmed[:40]
                return f"line {line_num}: expected column-1 NAME header (got: {preview!r})"
    except OSError as exc:
        raise OSError(f"{path}: {exc}") from exc
    return "no NAME header found (empty or comments only)"


def _check_qplib_file(path: Path) -> str | None:
    """Return None on pass, or an error reason string on failure."""
    tokens: list[str] = []
    try:
        with path.open("rb") as fh:
            prefix = fh.read(2)
            if not prefix:
                return "empty file"
            if prefix == GZIP_MAGIC:
                return "compressed gzip stream (otspot-io requires uncompressed text)"
            fh.seek(0)
            for line_num, raw in enumerate(fh, start=1):
                try:
                    line = raw.decode("utf-8")
                except UnicodeDecodeError:
                    return f"line {line_num}: non-UTF-8 / binary content"
                line = line.rstrip("\r\n")
                trimmed = line.strip()
                if not trimmed or trimmed.startswith("%") or trimmed.startswith("!"):
                    continue
                hash_idx = line.find("#")
                effective = line[:hash_idx] if hash_idx != -1 else line
                parts = effective.split()
                if not parts:
                    continue
                # Match otspot-io/src/qplib/parser.rs (read_string + finish_record):
                # each required header record consumes only its first token and
                # ignores any plain-text trailing annotation on the same line.
                tokens.append(parts[0])
                if len(tokens) >= 2:
                    break
    except OSError as exc:
        raise OSError(f"{path}: {exc}") from exc

    if len(tokens) < 2:
        return f"incomplete header (expected problem name and 3-char type code, got {len(tokens)} token(s))"
    name, type_code = tokens[0], tokens[1]
    if not name or len(type_code) != 3 or not type_code.isascii() or not type_code.isalpha():
        return f"unexpected header (name={name!r} type={type_code!r})"
    return None


def _check_cbf_file(path: Path) -> str | None:
    with path.open("rb") as fh:
        for line_num, raw in enumerate(fh, start=1):
            try:
                line = raw.decode("utf-8").strip()
            except UnicodeDecodeError:
                return f"line {line_num}: non-UTF-8 / binary content"
            if not line or line.startswith("#"):
                continue
            if line.split(maxsplit=1)[0] == "VER":
                return None
            return f"line {line_num}: expected VER header (got: {line[:40]!r})"
    return "no VER header found (empty or comments only)"


def check_file(path: Path, fmt: str) -> str | None:
    """Check a single file header for *fmt* ('mps', 'qps', 'qplib', or 'cbf')."""
    if fmt == "mps":
        return _check_mps_or_qps_file(path, allow_col1_dollar_comment=False)
    if fmt == "qps":
        return _check_mps_or_qps_file(path, allow_col1_dollar_comment=True)
    if fmt == "qplib":
        return _check_qplib_file(path)
    if fmt == "cbf":
        return _check_cbf_file(path)
    raise ValueError(f"unsupported format: {fmt}")


def sweep_directory(
    directory: Path,
    fmt: str,
    exts: tuple[str, ...] | None = None,
) -> tuple[int, list[tuple[Path, str]]]:
    """Sweep all files matching *exts* in *directory*.

    Returns ``(checked_count, failures)`` where each failure is ``(path, reason)``.
    Raises ``OSError`` on directory read or broken-symlink/I/O errors.
    """
    valid_exts = exts if exts is not None else DEFAULT_EXTS[fmt]
    if not directory.is_dir():
        return 0, []

    targets: list[Path] = []
    for entry in sorted(directory.iterdir(), key=lambda p: p.name):
        if entry.name.startswith(".") or entry.name == "Highs.log":
            continue
        if entry.suffix not in valid_exts:
            continue
        if entry.is_symlink() and not entry.exists():
            raise OSError(f"broken symlink: {entry}")
        if entry.is_file():
            targets.append(entry)

    failures: list[tuple[Path, str]] = []
    for path in targets:
        err = check_file(path, fmt)
        if err is not None:
            failures.append((path, err))
    return len(targets), failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Header smoke checker for MPS / QPS / QPLIB / CBF benchmark directories."
    )
    parser.add_argument(
        "--format",
        required=True,
        choices=sorted(DEFAULT_EXTS.keys()),
        help="File format grammar to apply (mps, qps, qplib, or cbf).",
    )
    parser.add_argument(
        "--dir",
        required=True,
        help="Target directory to sweep.",
    )
    parser.add_argument(
        "--ext",
        action="append",
        default=None,
        help="File extension to include (repeatable, case-sensitive). Defaults to format standard.",
    )
    parser.add_argument(
        "--require-nonempty",
        action="store_true",
        help="Fail (exit 1) if 0 matching files are found.",
    )
    args = parser.parse_args(argv)

    target_dir = Path(args.dir)
    if not target_dir.is_dir():
        if args.require_nonempty:
            print(f"  [smoke-fail] {target_dir}: directory does not exist")
            return 1
        return 0

    exts = tuple(args.ext) if args.ext else DEFAULT_EXTS[args.format]
    try:
        checked, failures = sweep_directory(target_dir, args.format, exts)
    except OSError as exc:
        print(f"  [smoke-error] {target_dir}: {exc}", file=sys.stderr)
        return 3

    if checked == 0:
        if args.require_nonempty:
            print(f"  [smoke-fail] {target_dir}: 0 matching {args.format} files (exts={list(exts)})")
            return 1
        return 0

    if failures:
        for path, reason in failures[:20]:
            print(f"  [smoke-fail] {path}: {reason}")
        if len(failures) > 20:
            print(f"  [smoke-fail] ... ({len(failures) - 20} more failures in {target_dir})")
        print(
            f"  [smoke-fail] {target_dir}: {len(failures)}/{checked} {args.format} file(s) failed header smoke"
        )
        return 1

    print(f"  [smoke-ok]  {target_dir} ({checked}/{checked} {args.format} headers ok)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
