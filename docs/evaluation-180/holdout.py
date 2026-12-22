"""Check #178 inputs before solving, then evaluate the fixed external corpus."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import shutil
import sys

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "docs/evaluation-178"
sys.path[:0] = [str(BASE), str(REPO / "scripts")]
from collect import check_inputs, digest, require
from conic_harness import classify, solve_one


def check(pin=None):
    manifest = json.loads((BASE / "manifest.json").read_text())
    tuning = check_inputs(manifest)
    require(len(tuning) == 34, "incomplete tuning set")
    with (BASE / "inputs.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "holdout"]
    errors = []
    for r in rows:
        path = Path(r["path"])
        archive = path.with_suffix(".cbf.gz")
        for p, field in [(path, "sha256"), (archive, "gz_sha256")]:
            if not p.is_file():
                errors.append(f"missing: {p}")
            elif digest(p) != r[field]:
                errors.append(f"hash mismatch: {p}")
        if not errors:
            require(gzip.decompress(archive.read_bytes()) == path.read_bytes(), str(path))
    require(not errors, "; ".join(errors))
    if pin is not None:
        pin.mkdir()
        suite = json.loads(Path("conic/manifest.json").read_text())
        for item in suite["problems"]:
            row = tuning[item["problem"]]
            require(item.setdefault("sha256", row["sha256"]) == row["sha256"], row["id"])
            target = pin / Path(row["path"]).name
            shutil.copyfile(row["path"], target)
            require(digest(target) == row["sha256"], str(target))
        (pin / "manifest.json").write_text(json.dumps(suite, indent=2) + "\n")
    print("Verified 34 tuning + 4 external inputs")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("revision", nargs="?", choices=["baseline", "current"])
    parser.add_argument("--pin", type=Path)
    args = parser.parse_args()
    revision = args.revision
    rows = check(args.pin)
    if revision is None:
        return
    root = Path("runs", revision).resolve()
    binary = Path("bin", revision, "solve_cbf").resolve(strict=True)
    status = 0
    with (root / "holdout.jsonl").open("x") as log:
        for row in rows:
            name = row["id"]
            rec = dict(problem=name, sha256=row["sha256"], oracle_used=False)
            if row["family"] == "misocp_QR":
                rec.update(result="UNSUPPORTED", reason="MISOCP outside continuous verifier")
            else:
                rec.update(solve_one(
                    name=name, cbf=Path(row["path"]).resolve(), binary=binary,
                    measure_solve=REPO / "scripts/measure_solve.py",
                    run_root=root / "holdout", unit_prefix="external", mem_max="12G",
                    ext_timeout=1000, eps=1e-6, verify_certificate=True))
                rec["result"], _ = classify(rec, None, 1e-4, 1e-7)
                if rec["result"] != "NO_ORACLE" or not rec["certificate"]["verified"]:
                    status = 1
            print(json.dumps(rec, allow_nan=False), file=log, flush=True)
            print(name, rec["result"], flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
