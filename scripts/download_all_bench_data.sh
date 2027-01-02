#!/bin/bash
# Bench data 一括取得・検証スクリプト
#
# 用途: data/ 配下の LP / QP / MIP bench data dir を取得・生成・検証する。
# 既に存在する dir は skip (synthetic QPLIB 系の regen を除く)。
#
# 前提:
#   - curl, python3 (3.8+), git, cargo (Rust toolchain)
#   - python pkg: scipy, numpy, cvxpy (osqp/mpc 生成器が import)
#   - emps コンパイル済み (Netlib 用、未存在なら自動 build)
#
# 使い方:
#   bash scripts/download_all_bench_data.sh                      # 全部取得
#   bash scripts/download_all_bench_data.sh --lp                 # LP のみ取得
#   bash scripts/download_all_bench_data.sh --qp                 # QP のみ取得
#   bash scripts/download_all_bench_data.sh --miplib-ext         # MIPLIB 2017 benchmark のみ取得
#   bash scripts/download_all_bench_data.sh --ci-subset          # CI subset (13 dataset, ~1.2 GiB) のみ取得
#   bash scripts/download_all_bench_data.sh --check              # 全 suite 検査 (既存厳格性を維持)
#   bash scripts/download_all_bench_data.sh --check <suite>      # 対象 suite / group のみ検査
#   bash scripts/download_all_bench_data.sh --ci-subset --check  # CI subset の確認のみ (--check ci-subset と同等)
#
# <suite> に指定できる値:
#   group : all, lp, qp, mip, miplib-ext, ci-subset
#   suite : lp_problems, lp_problems_infeas, lp_problems_extra, lp_problems_hard,
#           lp_problems_canary, lp_problems_unbounded, maros_meszaros, mpc_qp,
#           osqp_bench, osqp_bench_extra, osqp_bench_illscaled, qp_dense_a,
#           qp_infeasible, qp_unbounded, qplib, qplib_nonconvex,
#           qplib_nonconvex_official, qplib_unsupported, miplib_small, miplib_2017, cblib_socp
#
# 終了コード (--check 系):
#   0 = 対象 suite の dir 件数 / manifest / header smoke / coverage がすべて正常
#       (osqp_bench の任意 SuiteSparse 行 SS_* の欠損は opt-gap 警告のみで exit 0)
#   1 = 対象データ欠損・件数不足・sha256 不整合・header smoke 失敗・manifest 不整合
#   2 = 不正引数・未知の suite 名
#   3 = 検出器陳腐化 (DETECTOR_STALE) または読取エラー (READ_ERROR)
#
# 注意 (smoke 検査の保証範囲):
#   smoke_mps / smoke_qps / smoke_qplib は高速な header smoke であり、ファイル本文の
#   完全な構文・意味妥当性は保証しない。完全解析が必要な場合は otspot-io 実パーサ
#   (cargo test / scripts/bench_parallel.sh) を実行すること。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${OTSPOT_REPO_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"

ALL_LP_SUITES=(
  lp_problems
  lp_problems_infeas
  lp_problems_extra
  lp_problems_hard
  lp_problems_canary
  lp_problems_unbounded
)

ALL_QP_SUITES=(
  maros_meszaros
  mpc_qp
  osqp_bench
  osqp_bench_extra
  osqp_bench_illscaled
  qp_dense_a
  qp_infeasible
  qp_unbounded
  qplib
  qplib_nonconvex
  qplib_nonconvex_official
  qplib_unsupported
)

CI_SUBSET_SUITES=(
  lp_problems
  lp_problems_infeas
  lp_problems_extra
  lp_problems_unbounded
  maros_meszaros
  osqp_bench
  qplib
  mpc_qp
  miplib_small
  qplib_nonconvex
  qplib_nonconvex_official
  qp_dense_a
  cblib_socp
)

VALID_SUITES=(
  all lp qp mip miplib-ext ci-subset
  "${ALL_LP_SUITES[@]}"
  "${ALL_QP_SUITES[@]}"
  miplib_small
  miplib_2017
  cblib_socp
)

usage() {
  cat >&2 <<EOF
usage: $0 [--repo-root DIR] [--lp | --qp | --miplib-ext | --check [SUITE] | --ci-subset [--check]]
valid suites for --check: ${VALID_SUITES[*]}
EOF
}

is_valid_suite() {
  local needle=$1
  local s
  for s in "${VALID_SUITES[@]}"; do
    if [[ "$s" == "$needle" ]]; then
      return 0
    fi
  done
  return 1
}

MODE=""
CHECK_TARGET=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo-root)
      if [[ $# -lt 2 || -z "${2:-}" || "${2:-}" == --* ]]; then
        echo "[error] --repo-root requires a directory path" >&2
        usage
        exit 2
      fi
      REPO_ROOT="$(cd "$2" 2>/dev/null && pwd || echo "$2")"
      shift 2
      ;;
    --repo-root=*)
      val="${1#--repo-root=}"
      if [[ -z "$val" ]]; then
        echo "[error] --repo-root requires a directory path" >&2
        usage
        exit 2
      fi
      REPO_ROOT="$(cd "$val" 2>/dev/null && pwd || echo "$val")"
      shift
      ;;
    --lp)
      [[ -n "$MODE" ]] && { echo "[error] conflicting mode flags" >&2; usage; exit 2; }
      MODE="lp"
      shift
      ;;
    --qp)
      [[ -n "$MODE" ]] && { echo "[error] conflicting mode flags" >&2; usage; exit 2; }
      MODE="qp"
      shift
      ;;
    --miplib-ext)
      [[ -n "$MODE" ]] && { echo "[error] conflicting mode flags" >&2; usage; exit 2; }
      MODE="miplib-ext"
      shift
      ;;
    --ci-subset)
      [[ -n "$MODE" ]] && { echo "[error] conflicting mode flags" >&2; usage; exit 2; }
      if [[ "${2:-}" == "--check" ]]; then
        MODE="check"
        CHECK_TARGET="ci-subset"
        shift 2
      else
        MODE="ci-subset"
        shift
      fi
      ;;
    --check)
      [[ -n "$MODE" ]] && { echo "[error] conflicting mode flags" >&2; usage; exit 2; }
      MODE="check"
      if [[ $# -ge 2 && "${2:-}" != --* ]]; then
        CHECK_TARGET="$2"
        shift 2
      else
        CHECK_TARGET="all"
        shift
      fi
      ;;
    --check=*)
      [[ -n "$MODE" ]] && { echo "[error] conflicting mode flags" >&2; usage; exit 2; }
      MODE="check"
      CHECK_TARGET="${1#--check=}"
      if [[ -z "$CHECK_TARGET" ]]; then
        echo "[error] --check= requires a suite name" >&2
        usage
        exit 2
      fi
      shift
      ;;
    *)
      echo "[error] unknown argument: $1" >&2
      usage
      exit 2
      ;;
  esac
done

if [[ -z "$MODE" ]]; then
  MODE="all"
fi

if [[ "$MODE" == "check" ]]; then
  if ! is_valid_suite "$CHECK_TARGET"; then
    echo "[error] unknown suite for --check: '$CHECK_TARGET'" >&2
    usage
    exit 2
  fi
fi

if [[ ! -d "$REPO_ROOT" ]]; then
  echo "[error] repo root does not exist: $REPO_ROOT" >&2
  exit 2
fi
cd "$REPO_ROOT"

# Build usage flags string for error messages
case "$MODE" in
  all)   USAGE_FLAGS="" ;;
  check)
    if [[ "$CHECK_TARGET" == "all" ]]; then
      USAGE_FLAGS="--check"
    elif [[ "$CHECK_TARGET" == "ci-subset" ]]; then
      USAGE_FLAGS="--ci-subset --check"
    else
      USAGE_FLAGS="--check $CHECK_TARGET"
    fi
    ;;
  *)     USAGE_FLAGS="--$MODE" ;;
esac

# Count files in $1 whose suffix matches one of the remaining args (case-sensitive).
# Excludes dotfiles and Highs.log, and does not count broken symlinks.
count_matching_files() {
  local dir=$1
  shift
  local count=0
  local entry base ext matched
  if [[ ! -d "$dir" ]]; then
    echo 0
    return 0
  fi
  shopt -s nullglob
  for entry in "$dir"/*; do
    [[ -f "$entry" ]] || continue
    base="$(basename "$entry")"
    [[ "$base" == "Highs.log" ]] && continue
    matched=0
    for ext in "$@"; do
      if [[ "$base" == *"$ext" ]]; then
        matched=1
        break
      fi
    done
    if [[ "$matched" -eq 1 ]]; then
      count=$((count + 1))
    fi
  done
  shopt -u nullglob
  echo "$count"
}

check_dir() {
  local dir=$1
  local expect_min=$2
  local optional_total=$3
  shift 3
  if [[ -d "$dir" ]]; then
    local n
    n=$(count_matching_files "$dir" "$@")
    if [[ "$n" -ge "$expect_min" ]]; then
      if [[ "$optional_total" -gt "$expect_min" && "$n" -lt "$optional_total" ]]; then
        local opt_have=$((n - expect_min))
        local opt_total=$((optional_total - expect_min))
        echo "  [ok]      $dir ($n files, required >= $expect_min; optional SS_* $opt_have/$opt_total — opt-gap warn-only)"
      else
        echo "  [ok]      $dir ($n files, expected >= $expect_min)"
      fi
      return 0
    else
      echo "  [partial] $dir ($n files, expected >= $expect_min)"
      return 1
    fi
  else
    echo "  [missing] $dir"
    return 1
  fi
}

# Maros-Meszaros は件数でなく manifest の sha256 で検証する (古い cache の取り違えを検出)。
check_maros_manifest() {
  local dir=data/maros_meszaros
  local manifest="$SCRIPT_DIR/maros_meszaros_qps.sha256"
  if [[ ! -d "$dir" ]]; then
    echo "  [missing] $dir"
    return 1
  fi
  if (cd "$dir" && sha256sum -c --quiet "$manifest" >/dev/null 2>&1); then
    echo "  [ok]      $dir (sha256 matches $(basename "$manifest"))"
    return 0
  fi
  echo "  [stale]   $dir (sha256 mismatch or missing file vs $(basename "$manifest"); rerun scripts/maros_meszaros_download.sh)"
  return 1
}

check_python_qp_deps() {
  if ! python3 -c "import numpy, scipy" 2>/dev/null; then
    echo "[error] QP bench data 生成に必要な Python pkg (numpy / scipy) が host にない。" >&2
    echo "         Docker で実行 (推奨):" >&2
    echo "           docker run --rm -v \"\$PWD\":/workspace -w /workspace solver-dev \\" >&2
    echo "             bash scripts/download_all_bench_data.sh${USAGE_FLAGS:+ $USAGE_FLAGS}" >&2
    echo "         または host へ install:" >&2
    echo "           pip install numpy scipy cvxpy clarabel" >&2
    echo "         (cvxpy / clarabel は osqp_bench 系 generator のみで必要)" >&2
    exit 1
  fi
}

run_or_skip() {
  local dir=$1
  local expect=$2
  local cmd=$3
  local n=0
  if [[ -d "$dir" ]]; then
    n=$(ls "$dir" 2>/dev/null | wc -l | tr -d ' ')
  fi
  if [[ "$n" -ge "$expect" ]]; then
    echo "[skip] $dir already populated ($n/$expect)"
    return 0
  fi
  if [[ "$n" -gt 0 ]]; then
    echo "[partial] $dir ($n/$expect) — re-running to fill missing files"
  fi
  echo "[run] $cmd"
  eval "$cmd"
}

# Force-regenerate deterministic, network-free synthetic data.
regen() {
  local dir=$1
  local cmd=$2
  if [[ -n "$dir" && "$dir" == data/* ]]; then
    rm -rf "$dir"
  fi
  echo "[regen] $cmd"
  eval "$cmd"
}

ensure_emps_for_lp_downloads() {
  case "$MODE" in
    all|lp|ci-subset)
      bash "$SCRIPT_DIR/ensure_emps.sh"
      ;;
  esac
}

##############################################################################
# Header smoke checks (shared Python checker aligned with otspot-io parsers)
##############################################################################

smoke_qplib() {
  local dir=$1
  python3 "$SCRIPT_DIR/lib/bench_header_smoke.py" --format qplib --dir "$dir"
}

smoke_qps() {
  local dir=$1
  python3 "$SCRIPT_DIR/lib/bench_header_smoke.py" --format qps --dir "$dir"
}

smoke_mps() {
  local dir=$1
  python3 "$SCRIPT_DIR/lib/bench_header_smoke.py" --format mps --dir "$dir"
}

# Check directory presence & valid-extension count for one suite.
check_one_suite_dir() {
  local suite=$1
  case "$suite" in
    lp_problems)              check_dir data/lp_problems 109 109 .QPS .mps .lp .SIF ;;
    lp_problems_infeas)       check_dir data/lp_problems_infeas 29 29 .QPS .mps .lp .SIF ;;
    lp_problems_extra)        check_dir data/lp_problems_extra 4 4 .QPS .mps .lp ;;
    lp_problems_hard)         check_dir data/lp_problems_hard 53 53 .QPS .mps .lp ;;
    lp_problems_canary)       check_dir data/lp_problems_canary 27 27 .QPS .mps .lp .SIF ;;
    lp_problems_unbounded)    check_dir data/lp_problems_unbounded 12 12 .QPS .mps .lp ;;
    maros_meszaros)           check_maros_manifest ;;
    mpc_qp)                   check_dir data/mpc_qp 64 64 .qps ;;
    osqp_bench)               check_dir data/osqp_bench 30 62 .qps ;;
    osqp_bench_extra)         check_dir data/osqp_bench_extra 238 238 .qps ;;
    osqp_bench_illscaled)     check_dir data/osqp_bench_illscaled 126 126 .qps ;;
    qp_dense_a)               check_dir data/qp_dense_a 8 8 .qplib ;;
    qp_infeasible)            check_dir data/qp_infeasible 12 12 .qplib ;;
    qp_unbounded)             check_dir data/qp_unbounded 9 9 .qplib ;;
    qplib)                    check_dir data/qplib 41 41 .qplib ;;
    qplib_nonconvex)          check_dir data/qplib_nonconvex 45 45 .qplib ;;
    qplib_nonconvex_official) check_dir data/qplib_nonconvex_official 4 4 .qplib ;;
    qplib_unsupported)        check_dir data/qplib_unsupported 6 6 .qplib ;;
    miplib_small)             check_dir data/miplib_small 20 20 .mps ;;
    cblib_socp)               check_dir data/cblib_socp 22 22 .cbf ;;
    miplib_2017)              check_dir data/miplib_2017 1 1 .mps ;;
    *)
      echo "[error] internal: unhandled suite '$suite'" >&2
      return 2
      ;;
  esac
}

# Run header smoke for one suite. Returns 0 on pass/empty, 1 on smoke fail, 3 on I/O error.
smoke_one_suite() {
  local suite=$1
  case "$suite" in
    lp_problems|lp_problems_infeas|lp_problems_extra|lp_problems_hard|lp_problems_canary|lp_problems_unbounded)
      local rc=0 r1=0 r2=0
      smoke_qps "data/$suite" || r1=$?
      smoke_mps "data/$suite" || r2=$?
      rc=$(update_rc "$r1" "$r2")
      return "$rc"
      ;;
    maros_meszaros|mpc_qp|osqp_bench|osqp_bench_extra|osqp_bench_illscaled)
      smoke_qps "data/$suite"
      ;;
    qp_dense_a|qp_infeasible|qp_unbounded|qplib|qplib_nonconvex|qplib_nonconvex_official|qplib_unsupported)
      smoke_qplib "data/$suite"
      ;;
    cblib_socp)
      local file
      for file in "data/$suite/"*.cbf; do
        awk 'NF && $1 !~ /^#/ { ok=($1=="VER"); exit } END { exit !ok }' "$file" || return 1
      done
      ;;
    miplib_small|miplib_2017)
      smoke_mps "data/$suite"
      ;;
  esac
}

update_rc() {
  local cur=$1
  local next=$2
  if [[ "$next" -eq 3 || "$cur" -eq 3 ]]; then
    echo 3
  elif [[ "$next" -ne 0 || "$cur" -ne 0 ]]; then
    echo 1
  else
    echo 0
  fi
}

##############################################################################
# Check mode (--check [all | lp | qp | mip | miplib-ext | ci-subset | <suite>])
##############################################################################

if [[ "$MODE" == "check" ]]; then
  overall_rc=0
  TARGET_SUITES=()
  OPTIONAL_SMOKE_SUITES=()

  case "$CHECK_TARGET" in
    all)
      TARGET_SUITES=("${ALL_LP_SUITES[@]}" "${ALL_QP_SUITES[@]}" cblib_socp)
      OPTIONAL_SMOKE_SUITES=(miplib_small miplib_2017)
      ;;
    lp)
      TARGET_SUITES=("${ALL_LP_SUITES[@]}")
      ;;
    qp)
      TARGET_SUITES=("${ALL_QP_SUITES[@]}")
      ;;
    mip)
      TARGET_SUITES=(miplib_small)
      ;;
    miplib-ext)
      TARGET_SUITES=(miplib_2017)
      ;;
    ci-subset)
      TARGET_SUITES=("${CI_SUBSET_SUITES[@]}")
      ;;
    *)
      TARGET_SUITES=("$CHECK_TARGET")
      ;;
  esac

  echo "=== check: $CHECK_TARGET ==="
  for suite in "${TARGET_SUITES[@]}"; do
    set +e
    check_one_suite_dir "$suite"
    rc=$?
    set -e
    overall_rc=$(update_rc "$overall_rc" "$rc")
  done

  echo ""
  echo "=== parse smoke (header only; full parse requires otspot-io) ==="
  for suite in "${TARGET_SUITES[@]}"; do
    if [[ -d "data/$suite" ]]; then
      set +e
      smoke_one_suite "$suite"
      rc=$?
      set -e
      overall_rc=$(update_rc "$overall_rc" "$rc")
    fi
  done
  for suite in "${OPTIONAL_SMOKE_SUITES[@]}"; do
    if [[ -d "data/$suite" ]]; then
      set +e
      smoke_one_suite "$suite"
      rc=$?
      set -e
      overall_rc=$(update_rc "$overall_rc" "$rc")
    fi
  done

  echo ""
  echo "=== baseline CSV vs data dir ==="
  if command -v python3 &>/dev/null; then
    cov_args=(--repo-root "$REPO_ROOT")
    if [[ "$CHECK_TARGET" != "all" ]]; then
      for suite in "${TARGET_SUITES[@]}"; do
        cov_args+=(--dataset "$suite")
      done
    fi
    set +e
    python3 "$SCRIPT_DIR/check_data_coverage.py" "${cov_args[@]}"
    rc=$?
    set -e
    overall_rc=$(update_rc "$overall_rc" "$rc")
  else
    echo "  [error] python3 not found; cannot run CSV coverage check" >&2
    overall_rc=$(update_rc "$overall_rc" 3)
  fi

  echo ""
  if [[ "$overall_rc" -eq 0 ]]; then
    echo "[check:$CHECK_TARGET] all ok"
    exit 0
  elif [[ "$overall_rc" -eq 3 ]]; then
    echo "[check:$CHECK_TARGET] DETECTOR/IO ERROR — see above" >&2
    exit 3
  else
    echo "[check:$CHECK_TARGET] FAILED — see above" >&2
    exit 1
  fi
fi

##############################################################################
# LP suites
##############################################################################
if [[ "$MODE" == "all" || "$MODE" == "lp" ]]; then
  echo ""
  echo "########## LP data ##########"

  ensure_emps_for_lp_downloads

  run_or_skip data/lp_problems           109 "bash scripts/netlib_lp_download.sh"
  run_or_skip data/lp_problems_infeas    29  "bash scripts/netlib_lp_infeas_download.sh"
  run_or_skip data/lp_problems_extra     4   "bash scripts/lp_extra_download.sh"
  run_or_skip data/lp_problems_hard      53  "bash scripts/lp_hard_download.sh"
  run_or_skip data/lp_problems_canary    27  "bash scripts/lp_canary_setup.sh data/lp_problems_canary"
  run_or_skip data/lp_problems_unbounded 12  "python3 scripts/gen_unbounded_lp.py"
fi

##############################################################################
# QP suites
##############################################################################
if [[ "$MODE" == "all" || "$MODE" == "qp" ]]; then
  echo ""
  echo "########## QP data ##########"

  check_python_qp_deps

  # external repo 経由 (osqp_bench, mpc_qp)
  run_or_skip data/osqp_bench           62  "bash scripts/setup_extra_benches.sh && python3 scripts/gen_osqp_bench.py"
  run_or_skip data/mpc_qp               64  "python3 scripts/gen_mpc_qp.py"

  # gen 系
  run_or_skip data/osqp_bench_extra     238 "python3 scripts/gen_osqp_bench_extra.py"
  run_or_skip data/osqp_bench_illscaled 126 "python3 scripts/gen_osqp_bench_illscaled.py"
  regen data/qp_dense_a      "python3 scripts/gen_dense_a_qp.py"
  regen data/qp_infeasible   "python3 scripts/gen_infeasible_qp.py"
  regen data/qp_unbounded    "python3 scripts/gen_unbounded_qp.py"
  regen data/qplib_nonconvex "python3 scripts/gen_nonconvex_qp.py"

  # Maros-Meszaros / QPLIB: 専用 download script
  bash scripts/maros_meszaros_download.sh
  run_or_skip data/qplib                     41  "bash scripts/qplib_download.sh"
  run_or_skip data/qplib_nonconvex_official  4   "bash scripts/qplib_nonconvex_download.sh"
  run_or_skip data/qplib_unsupported         6   "bash scripts/qplib_unsupported_download.sh"
fi

##############################################################################
# MIP suites (--miplib-ext)
##############################################################################
if [[ "$MODE" == "miplib-ext" ]]; then
  echo ""
  echo "########## MIP data ##########"

  # MIPLIB 2017 benchmark: 240+ instances, ~317 MB (explicit opt-in, not in --all)
  # License: ZIB (academic/research), instances in MPS format
  # Source: https://miplib.zib.de/downloads/benchmark.zip
  run_or_skip data/miplib_2017 1 "bash scripts/miplib_2017_download.sh"
fi

##############################################################################
# CI subset suites
##############################################################################
if [[ "$MODE" == "ci-subset" ]]; then
  echo ""
  echo "########## CI subset LP data ##########"

  ensure_emps_for_lp_downloads

  run_or_skip data/lp_problems           109 "bash scripts/netlib_lp_download.sh"
  run_or_skip data/lp_problems_infeas    29  "bash scripts/netlib_lp_infeas_download.sh"
  run_or_skip data/lp_problems_extra     4   "bash scripts/lp_extra_download.sh"
  run_or_skip data/lp_problems_unbounded 12  "python3 scripts/gen_unbounded_lp.py"

  echo ""
  echo "########## CI subset QP data ##########"

  check_python_qp_deps

  run_or_skip data/osqp_bench            30  "bash scripts/setup_extra_benches.sh --no-suitesparse && python3 scripts/gen_osqp_bench.py"
  run_or_skip data/mpc_qp               64   "python3 scripts/gen_mpc_qp.py"
  regen data/qp_dense_a      "python3 scripts/gen_dense_a_qp.py"
  regen data/qplib_nonconvex "python3 scripts/gen_nonconvex_qp.py"
  bash scripts/maros_meszaros_download.sh
  run_or_skip data/qplib                41   "bash scripts/qplib_download.sh"
  run_or_skip data/qplib_nonconvex_official 4 "bash scripts/qplib_nonconvex_download.sh"
  run_or_skip data/miplib_small         20   "bash scripts/miplib_small_download.sh"
fi

if [[ "$MODE" == "all" || "$MODE" == "ci-subset" ]]; then
  bash scripts/cblib_download.sh
fi

echo ""
echo "[done] check status:"
case "$MODE" in
  ci-subset)  bash "$0" --repo-root "$REPO_ROOT" --ci-subset --check ;;
  lp)         bash "$0" --repo-root "$REPO_ROOT" --check lp ;;
  qp)         bash "$0" --repo-root "$REPO_ROOT" --check qp ;;
  miplib-ext) bash "$0" --repo-root "$REPO_ROOT" --check miplib-ext ;;
  *)          bash "$0" --repo-root "$REPO_ROOT" --check ;;
esac
