#!/usr/bin/env bash
# Run from a checkout with the CI subset present. Only generated tuning inputs run.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
if [[ $# == 2 && $1 == --check-records ]]; then
    cd "$2"
    python3 "$here/collect.py" --check-records
    exit 0
elif [[ $# != 0 ]]; then
    echo "usage: bash $0 [--check-records DIR]" >&2
    exit 2
fi
df -h /
(cd "$repo" && bash scripts/download_all_bench_data.sh --check ci-subset)
root=$(mktemp -d "${TMPDIR:-/tmp}/otspot-178.XXXXXXXX")
echo "Artifacts in $root"
cd "$root"
for revision in baseline current; do
    sha=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["revisions"][sys.argv[2]]["commit"])' "$here/manifest.json" "$revision")
    mkdir -p "$revision" "bin/$revision" "runs/$revision"
    gh api "repos/hika019/Otspot/tarball/$sha" | tar xzf - --strip-components=1 -C "$revision"
    (
        cd "$revision"
        export CARGO_TARGET_DIR="$root/$revision/target"
        cargo build --locked --release --features parallel --bin milp_solve --bin qps_benchmark --example solve_cbf
        cp target/release/{milp_solve,qps_benchmark,examples/solve_cbf} "$root/bin/$revision/"
    )
done
sha256sum bin/*/* > binaries.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
python3 current/scripts/gen_measure_mvp.py --tier ci --out-root mvp --verify
python3 current/scripts/gen_conic_bench.py --out conic --scales 1000,10000 --seeds 1,2
python3 "$here/collect.py" --check
run_sweep() {
    local prefix=$1
    shift
    python3 current/scripts/run_conic_sweep.py --suite-root "$root/conic" \
        --run-root "$d/$prefix" --skip-generate --scales 1000,10000 --seeds 1,2 \
        --jobs 1 --timeout 1000 --eps 1e-6 --mem-max 12G --binary "$bin/solve_cbf" \
        --jsonl "$d/$prefix.jsonl" --csv "$d/$prefix.csv" --table-out "$d/$prefix.md" "$@"
}
status=0
for revision in baseline current; do
    d="$root/runs/$revision"
    bin="$root/bin/$revision"
    bash current/scripts/measure_baseline.sh --suite-root "$root/mvp" --run-root "$d/mvp" \
        --timeout 1000 --ext-timeout 1300 --mem-max 12G --eps 1e-6 --threads 1 --jobs 1 \
        --bin-dir "$bin" --jsonl "$d/mvp.jsonl" --table-out "$d/mvp.md"
    python3 current/scripts/measure_report.py check-schema "$d/mvp.jsonl" --require-all-ok || status=1
    run_sweep conic || status=1
done
for revision in baseline current; do
    d="$root/runs/$revision"
    bin="$root/bin/$revision"
    run_sweep cert --verify-certificate || status=1
done
python3 "$here/collect.py"
exit "$status"
