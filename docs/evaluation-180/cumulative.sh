#!/usr/bin/env bash
# Run from a fresh directory with mvp/, conic/, holdout/ and bin/{baseline,current,tag}.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
scripts=$repo/scripts
root=$PWD
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
df -h /
(cd "$repo" && bash scripts/download_all_bench_data.sh --check ci-subset)
for v in baseline current tag; do
    for solver in milp_solve qps_benchmark solve_cbf; do
        test -x "bin/$v/$solver"
    done
done
mkdir runs
python3 "$here/holdout.py" --pin runs/pinned
sha256sum bin/*/{milp_solve,qps_benchmark,solve_cbf} > runs/binaries.sha256
status=0
record() {
    local name=$1 rc=0
    shift
    "$@" >"$d/$name.log" 2>&1 || rc=$?
    echo "$v $name $rc" | tee -a runs/exit.txt
    if ((rc != 0)); then status=1; fi
}
sweep() {
    record "$1" python3 "$scripts/run_conic_sweep.py" --suite-root "$root/runs/pinned" \
        --run-root "$d/$1" --skip-generate --scales 1000,10000 --seeds 1,2 \
        --jobs 1 --timeout 1000 --eps 1e-6 --mem-max 12G --binary "$bin/solve_cbf" \
        --jsonl "$d/$1.jsonl" --csv "$d/$1.csv" --table-out "$d/$1.md" --mode "$2"
}
for v in baseline current tag; do
    d=$root/runs/$v
    bin=$root/bin/$v
    mkdir "$d"
    record mvp bash "$scripts/measure_baseline.sh" --suite-root "$root/mvp" --run-root "$d/mvp" \
        --timeout 1000 --ext-timeout 1300 --mem-max 12G --eps 1e-6 --threads 1 --jobs 1 \
        --bin-dir "$bin" --jsonl "$d/mvp.jsonl" --table-out "$d/mvp.md"
    record schema python3 "$scripts/measure_report.py" check-schema "$d/mvp.jsonl" --require-all-ok
    sweep conic crosscheck
done
for v in baseline current; do
    d=$root/runs/$v
    bin=$root/bin/$v
    sweep cert strict
done
for v in baseline current; do
    d=$root/runs/$v
    record holdout python3 "$here/holdout.py" "$v"
done
python3 "$here/records.py"
exit "$status"
