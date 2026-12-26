#!/usr/bin/env bash
# Run in an empty directory, from a clone containing all three solver revisions.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
root=$PWD
df -h /
(cd "$repo" && bash scripts/download_all_bench_data.sh --check ci-subset)
mkdir bin holdout
build() {
    local version=$1 sha=$2
    mkdir "$version" "bin/$version"
    git -C "$repo" archive "$sha" | tar xf - -C "$version"
    (
        cd "$version"
        export CARGO_TARGET_DIR="$root/$version/target"
        cargo build --locked --release --features parallel --bin milp_solve --bin qps_benchmark --example solve_cbf
        cp target/release/{milp_solve,qps_benchmark,examples/solve_cbf} "$root/bin/$version/"
    )
}
build baseline 0d3deac0aa5645074eb3827588486a295a2d5593
build current "${1:-eedaa1f30e3c123c2fb6aeae1c166c4791411f5e}"
build tag 897e05679908f41ea298d6e48c69d2ebeeb252ea
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
# Recreate #178 using its original oracle, including exact reference values.
mkdir generator
git -C "$repo" archive 99c2c227 scripts | tar xf - -C generator
python3 generator/scripts/gen_measure_mvp.py --tier ci --out-root mvp --verify
python3 generator/scripts/gen_conic_bench.py --out conic --scales 1000,10000 --seeds 1,2
for name in 10_0_4_w chainsing-1000-2 nql180 qssp90; do
    curl -fsSL "https://cblib.zib.de/download/all/$name.cbf.gz" -o "holdout/$name.cbf.gz"
    gzip -dc "holdout/$name.cbf.gz" > "holdout/$name.cbf"
done
python3 "$repo/docs/evaluation-180/holdout.py"
