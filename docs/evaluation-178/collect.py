"""Validate the frozen #178 tuning inputs and extract the v2 records.

Run from a separate experiment directory. Never load or execute holdout instances.
"""
import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_inputs(manifest):
    table = HERE / "inputs.csv"
    require(digest(table) == manifest["input_table_sha256"], "input table changed")
    with table.open() as f:
        rows = list(csv.DictReader(f))
    ids = {x["id"] for x in rows}
    require(len(ids) == len(rows) == len({x["sha256"] for x in rows}), "duplicate input")
    keep = {x["id"] for x in rows if x["split"] == "holdout"}
    holdout = manifest["holdout"]
    require(holdout["execute"] is False and len(keep) == len(holdout["ids"]) == 4
            and keep == set(holdout["ids"]), "holdout drift")
    used = holdout["previously_measured"]
    for row in rows:
        require(row["split"] in ("tuning", "holdout"), "unknown split")
        if row["split"] == "holdout":
            require(row["id"] not in used and row["sha256"] not in used.values(),
                    f"previously measured holdout: {row['id']}")
    for suite in manifest["tuning"]:
        problems = json.loads(Path(suite, "manifest.json").read_text())["problems"]
        index = {x["id"]: x for x in rows if x["split"] == "tuning"
                 and x["path"].startswith(suite + "/")}
        require(len(index) == len(problems) and set(index) == {p["problem"] for p in problems},
                f"{suite}: incomplete selection")
        for p in problems:
            item = index[p["problem"]]
            path = Path(suite, p.get("dir", ""), p["file"])
            require(str(path) == item["path"] and digest(path) == item["sha256"], str(path))
            reference = float(item["reference"])
            field = "known_objective" if suite == "mvp" else "objective"
            require(p.get(field) == reference, f"{path}: {field} changed")
            if suite == "mvp":
                meta = json.loads((path.parent / "meta.json").read_text())
                require(meta.get(field) == reference, f"{path}: meta.json {field} changed")
            for field in ("seed", "family", "scale"):
                require(str(p[field]) == item[field], f"{path}: {field}")
    return {x["id"]: x for x in rows if x["split"] == "tuning"}


def load(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    records = [r for r in rows if "_meta" not in r]
    by_id = {r["problem"]: r for r in records}
    require(len(by_id) == len(records), f"{path}: duplicate result")
    return by_id


def collect(version, inputs):
    root = Path("runs", version)
    mvp, cones, certs = [load(root / (s + ".jsonl")) for s in ("mvp", "conic", "cert")]
    for group, rows in (("mvp", mvp), ("conic", cones), ("conic", certs)):
        expected = {k for k, x in inputs.items() if x["path"].startswith(group + "/")}
        require(rows.keys() == expected, f"{version}/{group}: missing or unexpected records")
    for key, item in inputs.items():
        cone = key in cones
        src = root / ("conic" if cone else "mvp") / key
        env = dict(line.split("=", 1) for line in (src / "run.env").read_text().splitlines())
        require(env["RUN_ENV_SCHEMA"] == "2", f"{src}: expected v2")
        r = cones[key] if cone else mvp[key]
        counter = r.get("counters", {})
        cert = certs.get(key, {}).get("certificate", {})
        metrics = cert.get("metrics", {}).get("solved", {})
        qp = item["family"] == "qp"
        mip = item["family"] == "milp"
        log = (src / "stdout.log").read_text() if qp else ""
        residual = dict(re.findall(r"\b(pfn|dfr|bf)=([0-9.eE+-]+)", log))
        out = dict(version=version, id=key, run_class=r["run_class"], status=r["solver_status"],
                   check=r.get("result", r.get("obj_match")), objective=r.get("objective"),
                   obj_rel_err=r.get("obj_rel_err"), gen_ms=r.get("gen_ms"),
                   parse_ms=r.get("parse_ms"),
                   solve_ms=r.get("solve_ms") if not cone else
                   (None if r.get("solver_time_s") is None else round(1000 * r["solver_time_s"], 6)))
        for field in ("wall_ms", "measurement_overhead_ms", "harness_total_ms",
                      "process_maxrss_bytes", "cgroup_peak_bytes", "cgroup_peak_status",
                      "scope_applied", "effective_limit_bytes", "oom_kill", "oom_kill_status",
                      "oom_evidence", "exit"):
            out[field] = env[field.upper()]
        out.update(alloc_bytes=r.get("alloc_bytes"), alloc_count=r.get("alloc_count"),
                   iterations=r.get("solver_iters", counter.get("iterations")),
                   nodes=counter.get("nodes") if mip else None,
                   lp_iters_total=counter.get("lp_iters_total") if mip else None,
                   build_rows_scanned_nnz=counter.get("build_rows_scanned_nnz") if mip else None,
                   factor_attempts=counter.get("kkt_factorize_attempts"),
                   pfn=residual.get("pfn"), dfr=residual.get("dfr"), bf=residual.get("bf"),
                   cert_result=certs.get(key, {}).get("result"),
                   cert_gap_rel=metrics.get("gap_rel"),
                   cert_complementarity_rel=metrics.get("complementarity_rel"),
                   cert_max_rel=max((v for k, v in metrics.items()
                                     if k.endswith("_rel") and v is not None), default=None))
        yield out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify input hashes only")
    parser.add_argument("--check-records", action="store_true",
                        help="compare a saved run with the published table")
    args = parser.parse_args()
    manifest = json.loads((HERE / "manifest.json").read_text())
    inputs = check_inputs(manifest)
    if args.check:
        print(f"Verified {len(inputs)} tuning inputs")
        return
    rows = [row for v in manifest["revisions"] for row in collect(v, inputs)]
    with io.StringIO(newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        table = Path("measurements.csv")
        if args.check_records:
            require(f.getvalue() == (HERE / table).read_text(), "measurement table differs")
            print(f"Verified {len(inputs)} inputs and {len(rows)} records")
        else:
            table.write_text(f.getvalue())


if __name__ == "__main__":
    main()
