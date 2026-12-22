#!/bin/bash
set -eu -o pipefail
d=$PWD
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
bin=$(realpath "$d/../cumulative/bin/current/solve_cbf")
mkdir "$d/sweep" "$d/meta"
sha256sum "$bin" scripts/{run_conic_sweep,run_metamorphic,conic_verify,conic_harness,gen_conic_bench,cbflib,measure_solve}.py "$d/suite/manifest.json" > "$d/harness.sha256"
common=(--binary "$bin" --suite-root "$d/suite" --seeds 1,2 --jobs 1 --timeout 1000 --eps 1e-6 --mem-max 12G --oracle-time-limit 180)
for group in sweep meta; do
    out=$d/$group
    if [[ $group = sweep ]]; then
        cmd=(scripts/run_conic_sweep.py --mode strict --skip-generate --scales 1000,10000,100000,1000000 --run-root "$out/runs" --csv "$out/out.csv")
    else
        cmd=(scripts/run_metamorphic.py --out-root "$out" --max-scale 10000 --transforms perm,objscale2,objscale0.5,rowsscale2,rowsscale0.5,blockperm --verify-certificate)
    fi
    cmd=(python3 "${cmd[@]}" "${common[@]}" --jsonl "$out/out.jsonl" --table-out "$out/summary.md")
    printf '%q ' "${cmd[@]}" >"$out/command"
    date -u +%FT%TZ >"$out/start"
    rc=0
    "${cmd[@]}" >"$out/run.log" 2>&1 || rc=$?
    echo "$rc" >"$out/exit.code"
    date -u +%FT%TZ >"$out/end"
    echo "$group: rc=$rc"
done
sha256sum -c "$d/harness.sha256"
test "$(cat "$d/sweep/exit.code")" = 0 && test "$(cat "$d/meta/exit.code")" = 0
