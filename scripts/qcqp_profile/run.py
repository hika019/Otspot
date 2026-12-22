"""Linux #122 comparison. Run 'prepare DIR', then 'run DIR' in this checkout."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REVS = {"v077": "897e05679908f41ea298d6e48c69d2ebeeb252ea",
        "main": "fe0e47cc961668421e8a12f20d1efa9e30ea0aff", "candidate": None}
# name -> (variable count, row count, storage only)
CASES = {"large": (100_000, 10_000, True), "medium": (10_000, 1_000, True),
         "local": (96, 64, False), "shared": (96, 64, False),
         "mixed": (96, 64, False), "dense": (16, 8, False)}


def fixture(name, n, m):
    # min 3-sum(x), 0<=x<=1. Every row is tight at all ones.
    quad, linear = [], []
    for k in range(1, m + 1):
        if name == "mixed" and k % 2 == 0:
            continue
        i = 1 if name == "shared" else k
        j = i % n + 1
        if name == "dense":
            quad.extend(f"{k} {u} {v} -1" for u in range(2, n + 1) for v in range(1, u))
            linear.append(f"{k} {i} {n*(n-1)//2}")
        else:
            if name == "mixed":
                quad.extend([f"{k} {j} {i} -0.5"] * 2)
            else:
                quad.append(f"{k} {j} {i} -1")
            linear.append(f"{k} {i} 1")
    fields = [name, "QCQ", "minimize", n, m, 0, -1, 0, 3, len(quad), *quad,
              len(linear), *linear, "1e20", "-1e20", 0, 0, 0, 0, 0, 1, 0, *([0] * 8)]
    return "".join(f"{v}\n" for v in fields)


def append(path, s):
    with path.open("a") as f:
        f.write("\n" + s + "\n")


def prepare(out, tag):
    tree = out / tag
    tree.mkdir()
    rev = REVS[tag]
    paths = ["Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "src",
             "otspot-core", "otspot-num", "otspot-io", "otspot-model", "otspot-dev", "otspot-py"]
    if rev:
        archive = subprocess.check_output(["git", "archive", rev, "--", *paths], cwd=ROOT)
        subprocess.run(["tar", "-x", "-C", tree], input=archive, check=True)
    else:
        files = subprocess.check_output(["git", "ls-files", "-co", "--exclude-standard", "-z",
                                         "--", *paths], cwd=ROOT)
        for name in files.decode().split("\0"):
            if name and (ROOT / name).is_file():
                (tree / name).parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(ROOT / name, tree / name)
    src = tree / "otspot-core/src"
    conic = src / "conic/mod.rs"
    conic.write_text(conic.read_text().replace("mod nonconvex;", "pub(crate) mod nonconvex;"))
    typ = "NonconvexQcqp" if rev else "GlobalProblem<CompactRow>"
    append(src / "conic/nonconvex.rs", f"""
pub(crate) fn profile_relax(qp: &{typ}) -> ConicProblem {{
    build_relax(&build_static(qp), &qp.lb, &qp.ub)
}}""")
    adapter = "build_nonconvex_raw" if rev else "build_compact_raw"
    global_solve = "solve_global_qcqp" if rev else "solve_global_compact_qcqp"
    append(src / "qp/qcqp_route.rs",
           f"const PROFILE_DENSE: bool = {str(bool(rev)).lower()};\n"
           f"use self::{adapter} as profile_adapter;\n"
           f"use crate::conic::{global_solve} as profile_global;\n" +
           (HERE / "route.rs").read_text())
    (tree / "tests").mkdir()
    test = tree / "tests/qcqp_profile.rs"
    shutil.copyfile(HERE / "probe.rs", test)
    for case, (n, m, storage) in CASES.items():
        append(test, f'#[test] fn stages_{case}() {{ run("{case}", {n}, {m}, false, {str(storage).lower()}); }}')
        if not storage:
            append(test, f'#[test] fn e2e_{case}() {{ run("{case}", {n}, {m}, true, false); }}')
    # A shared Cargo target can reuse another workspace's same-name binary.
    # Keep the three builds separate even when CARGO_TARGET_DIR is inherited.
    subprocess.run(["cargo", "nextest", "archive", "--release", "--features", "parallel",
                    "--target-dir", tree / "target",
                    "-p", "otspot", "--test", "qcqp_profile", "--archive-file",
                    out / f"{tag}.tar.zst"], cwd=tree, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "run"])
    p.add_argument("out", type=Path)
    p.add_argument("--versions", nargs="+", choices=REVS, default=list(REVS))
    p.add_argument("--reps", type=int, default=3)
    a = p.parse_args()
    out = a.out.resolve()
    inputs = out / "input"
    inputs.mkdir(parents=True, exist_ok=True)
    for name, (n, m, _) in CASES.items():
        file = inputs / name
        data = fixture(name, n, m).encode()
        if a.action == "prepare" and not file.exists():
            file.write_bytes(data)
        if file.read_bytes() != data:
            raise ValueError(file)
        print(name, hashlib.sha256(data).hexdigest(), flush=True)
    if a.action == "prepare":
        for tag in a.versions:
            prepare(out, tag)
        return
    for tag in a.versions:
        for path in [out / f"{tag}.tar.zst", out / tag / "tests/qcqp_profile.rs"]:
            print(path, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
    for rep in range(a.reps):
        shift = rep % len(a.versions)
        for tag in a.versions[shift:] + a.versions[:shift]:
            log_path = out / f"{tag}-{rep}.log"
            with log_path.open("x") as log:
                subprocess.run(["cargo", "nextest", "run", "--no-capture", "--no-fail-fast",
                                "--archive-file", out / f"{tag}.tar.zst"],
                               cwd=out / tag, check=True, stdout=log, stderr=subprocess.STDOUT,
                               env=dict(os.environ, QCQP_INPUT=str(inputs), RAYON_NUM_THREADS="1"))
            report = log_path.read_text()
            expected = 0 if tag == "candidate" else 1
            if report.count("QCQP refused dense_bytes=") != expected or "10 passed" not in report:
                raise ValueError(f"unexpected gate or test count for {tag} in {log_path}")


if __name__ == "__main__":
    main()
