"""Extract comparable per-instance records, retaining failures and unsupported inputs."""
import csv
from pathlib import Path

from holdout import BASE, check
from collect import digest, load, require


def rows(version, inputs):
    root = Path("runs", version)
    for suite in ["mvp", "conic", "cert", "holdout"]:
        if version == "tag" and suite in {"cert", "holdout"}:
            continue  # no --dump
        data = load(root / f"{suite}.jsonl")
        group = "conic" if suite == "cert" else suite
        ids = {k for k, row in inputs.items() if row["path"].startswith(group + "/")}
        require(ids == data.keys(), f"{root}/{suite}: incomplete")
        for name, r in data.items():
            inp = inputs[name]
            cert = r.get("certificate") or {}
            metrics = cert.get("metrics", {}).get("solved", {})
            if suite != "mvp":
                require(r["sha256"] == inp["sha256"], f"{name}: input changed")
            if suite != "holdout":
                require(r["known_objective"] == float(inp["reference"]), f"{name}: oracle drift")
            unsupported = inp["family"] == "misocp_QR"
            if unsupported:
                require(r["result"] == "UNSUPPORTED", name)
                env = {}
            else:
                if suite in {"cert", "holdout"}:
                    require(isinstance(cert.get("verified"), bool), f"{name}: missing verdict")
                    sidecar = Path(r["certificate_dump"]).parents[2]
                else:
                    sidecar = root / suite / name
                env = dict(line.split("=", 1) for line in (sidecar / "run.env").read_text().splitlines())
                require(env["RUN_ENV_SCHEMA"] == "2", str(sidecar))
            dump = Path(r["certificate_dump"]) if "certificate_dump" in r else None
            counts = r.get("counters") or {}
            seconds = r.get("solver_time_s")
            result = dict(version=version, suite=suite, id=name, family=inp["family"],
                          run_class=r.get("run_class"), status=r.get("solver_status"),
                          check=r.get("result", r.get("obj_match")), objective=r.get("objective"),
                          obj_rel_err=r.get("obj_rel_err"), verified=cert.get("verified"),
                          reason=r.get("reason", cert.get("reason")),
                          dump_sha256=digest(dump) if dump and dump.is_file() else None,
                          iterations=r.get("solver_iters", counts.get("iterations")),
                          nodes=counts.get("nodes") if inp["family"] == "milp" else None,
                          lp_iters=counts.get("lp_iters_total") if inp["family"] == "milp" else None,
                          factors=counts.get("kkt_factorize_attempts"),
                          alloc_bytes=r.get("alloc_bytes"), parse_ms=r.get("parse_ms"),
                          solve_ms=r.get("solve_ms") if seconds is None else round(seconds*1000, 6))
            for field in ("wall_ms", "harness_total_ms", "process_maxrss_bytes", "cgroup_peak_bytes",
                          "cgroup_peak_status", "effective_limit_bytes", "oom_kill", "oom_kill_status"):
                result[field] = env.get(field.upper())
            for field in ("primal", "primal_cone", "stationarity", "dual_cone", "equality_dual",
                          "gap", "complementarity", "objective", "dump_objective"):
                result[field + "_rel"] = metrics.get(field + "_rel")
            yield result


if __name__ == "__main__":
    check()
    with (BASE / "inputs.csv").open() as f:
        inputs = {r["id"]: r for r in csv.DictReader(f)}
    records = [row for v in ("baseline", "current", "tag") for row in rows(v, inputs)]
    with Path("runs/cumulative.csv").open("w") as f:
        writer = csv.DictWriter(f, list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
