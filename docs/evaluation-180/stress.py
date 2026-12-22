"""Run in the stress artifact directory after the strict and metamorphic sweeps."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from conic_verify import _blocks, _problem, _read_dump


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def geometry(doc, dump):
    sizes = [n for kind, n in doc.con_blocks if kind in ("Q", "QR")]
    values = [abs(v) for v in doc.a_coord.values() if v]
    norms = [0.] * doc.m
    for (i, _), a in doc.a_coord.items():
        norms[i] = math.hypot(norms[i], a)
    nonzero = list(filter(bool, norms))
    margins = []
    if dump.is_file():
        try:
            s = _read_dump(dump, doc)[2]
        except (ValueError, ArithmeticError):
            s = None
        if s is not None:
            for kind, start, end in _blocks(doc):
                if kind == "Q":
                    head, first = s[start], start + 1
                elif kind == "QR":
                    u, v = s[start:start + 2]
                    head, first = math.sqrt(2 * max(u, 0.) * max(v, 0.)), start + 2
                else:
                    continue
                tail = math.hypot(*s[first:end])
                margins.append((head - tail) / max(1., abs(head), tail))
    return dict(n=doc.n, m=doc.m, cones=len(sizes), max_dimension=max(sizes),
                a_nnz=len(values), density=len(values)/(doc.m * doc.n),
                a_range=max(values)/min(values), row_norm_range=max(nonzero)/min(nonzero),
                min_margin=min(margins, default=None),
                near_boundary=sum(abs(v) <= 1e-6 for v in margins) if margins else None)


def row(record, folder):
    name = record["problem"]
    path = Path(folder, name + ".cbf")
    sha = digest(path)
    if sha != record.get("sha256", sha):
        raise ValueError(f"{name}: changed CBF")
    dump = Path(record["certificate_dump"])
    certificate = record.get("certificate") or {}
    metrics = certificate.get("metrics", {})
    fields = """problem base family seed scale result run_class solver_status objective
                known_objective oracle_status predicted_objective variant_oracle variant_oracle_status
                harness_prediction_check obj_rel_err solver_iters solver_time_s wall_ms
                process_maxrss_bytes cgroup_memory_peak_bytes cgroup_peak_status effective_limit_bytes
                oom_kill oom_kill_status""".split()
    result = {k: record.get(k) for k in fields}
    result.update(sha256=sha, dump_sha256=digest(dump) if dump.is_file() else None,
                  verified=certificate.get("verified"), reason=certificate.get("reason"),
                  errors=" | ".join(record.get("evaluation_errors", [])))
    env = dump.parents[2] / "run.env"
    measured = dict(line.split("=", 1) for line in env.read_text().splitlines()) if env.exists() else {}
    result["harness_total_ms"] = measured.get("HARNESS_TOTAL_MS")
    for scope in ("solved", "original"):
        for key, value in metrics.get(scope, {}).items():
            if key.endswith("_rel"):
                result[scope + "_" + key] = value
    result.update(geometry(_problem(path), dump))
    return result


def extract():
    expected = {f"{f}_s{s}_b{b}" for f, s, b in itertools.product(
        ("socp_ball", "socp_portfolio", "qcqp_ball", "qcqp_portfolio"),
        (1, 2), (1000, 10000, 100000, 1000000))}
    rows = []
    for group, folder in (("sweep", "suite"), ("meta", "meta/derived")):
        with Path(group, "out.jsonl").open() as source:
            records = [r for r in map(json.loads, source) if "_meta" not in r]
        names = {r["problem"] for r in records}
        if len(records) != len(names) or names != expected:
            raise ValueError(f"{group}: duplicate or mismatched cases {expected ^ names}")
        rows.extend(row(r, folder) for r in records)
        expected = {name + "__" + transform for name in names if name.endswith(("_b1000", "_b10000"))
                    for transform in ("perm", "objx2", "objx05", "rowx2", "rowx05", "blockperm")}
    with Path("stress.csv").open("w") as out:
        writer = csv.DictWriter(out, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    extract()
