#!/usr/bin/env bash
# Build only in a fresh scratch tree. Run the two policies sequentially with the same binary.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
out=$(realpath "$2")
df -h /
case "$1" in
  prepare)
    rev=$(git -C "$repo" rev-parse "$3^{commit}")
    mkdir "$out" "$out/src"
    echo "$rev" > "$out/revision"
    git -C "$repo" archive "$rev" Cargo.toml Cargo.lock rust-toolchain.toml src \
        otspot-{core,num,io,model,dev,py} | tar x -C "$out/src"
    cd "$out/src"
    python3 - <<'PY'
from pathlib import Path

def inject(path, original, replacement):
    file = Path(path)
    text = file.read_text()
    if text.count(original) != 1:
        raise ValueError(f"instrumentation target changed in {path}")
    file.write_text(text.replace(original, replacement))

inject("otspot-core/src/mip/mod.rs", "node.prop_seed.as_deref(),", """{
                    static FULL: std::sync::LazyLock<bool> = std::sync::LazyLock::new(||
                        std::env::var("PROP127").unwrap() == "full");
                    if *FULL { None } else { node.prop_seed.as_deref() }
                },""")
inject("otspot-dev/src/bin/milp_solve.rs", "    print_measurement_stats(mip_work);", """
    print_measurement_stats(mip_work);
    println!("policy: {}", std::env::var("PROP127").unwrap());
    println!("solution: {:?}", res.solution);
""")
PY
    cargo build --locked --release --features parallel --bin milp_solve
    cp "${CARGO_TARGET_DIR:-target}/release/milp_solve" "$out/"
    (cd "$out" && sha256sum milp_solve > executable.sha256)
    ;;
  run)
    suite=$(realpath "$3")
    cd "$repo"
    bash scripts/download_all_bench_data.sh --check ci-subset
    (cd "$out" && sha256sum -c executable.sha256)
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
    for rep in 1 2 3; do
        order=(full seeded)
        if [[ $rep == 2 ]]; then order=(seeded full); fi
        for mode in "${order[@]}"; do
            d="$out/$mode.$rep"
            mkdir "$d"
            PROP127="$mode" bash scripts/measure_baseline.sh --suite-root "$suite" \
                --families milp --run-root "$d" --timeout 1000 --ext-timeout 1300 \
                --eps 1e-6 --threads 1 --jobs 1 --mem-max 12G --bin-dir "$out" \
                --jsonl "$d/results.jsonl" --table-out "$d/table.md"
            python3 scripts/measure_report.py check-schema "$d/results.jsonl" --require-all-ok
        done
    done
    python3 scripts/presolve127.py "$out" "$suite" > "$out/comparison.csv"
    ;;
  *) exit 2 ;;
esac
