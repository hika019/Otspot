"""Verify the six pinned MILPs independently and export all paired observations."""

import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

INDEX = Path(__file__).resolve().parents[1] / "docs/evaluation-178/inputs.csv"
EPS = Fraction("1e-6")


def require(test, source):
    if not test:
        raise ValueError(f"unexpected measurement or invalid certificate in {source}")


def integer(token):
    number = Fraction(token)
    require(number.denominator == 1, token)
    return int(number)


def read_model(path, spec):
    # Only these hash-pinned MPS inputs. Each variable is integer, lower bound 0.
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == spec["sha256"], path)
    rows, columns, rhs, upper = {}, {}, {}, {}
    for line in raw.decode().splitlines():
        key, *values = line.split()
        if not line.startswith(" "):
            section = key
        elif section == "ROWS" and key != "N":
            rows[values[0]] = key
        elif section == "COLUMNS" and values[0] != "'MARKER'":
            col = columns.setdefault(key, {})
            for name, val in zip(values[::2], values[1::2], strict=True):
                col[name] = integer(val)
        elif section == "RHS":
            rhs[values[0]] = integer(values[1])
        elif section == "BOUNDS":
            upper[values[1]] = 1 if key == "BV" else integer(values[2])
    require(rows.keys() == rhs.keys() and columns.keys() == upper.keys(), path)
    require(len(columns) == int(spec["n"]) and len(rows) == int(spec["m"]), path)
    return rows, columns, rhs, upper


def lower_bound(model):
    rows, columns, rhs, upper = model
    if rows == {"CAP": "L"}:
        # Minimum cost with capacity t, considering one more variable at a time.
        costs = [0] * (rhs["CAP"] + 1)
        for key, col in columns.items():
            w = col["CAP"]
            costs = [min(costs[t - k * w] + k * col["OBJ"]
                         for k in range(min(upper[key], t // w) + 1))
                     for t in range(len(costs))]
        return costs[-1]
    # Dual multipliers 1 on covering inequalities, zero elsewhere.
    cover = [i for i in rows if rows[i] == "G"]
    for key, col in columns.items():
        require(sum(col.get(i, 0) for i in cover) <= col["OBJ"], key)
    return sum(rhs[i] for i in cover)


def violation(model, x, opt):
    rows, columns, rhs, upper = model
    point = dict(zip(columns, x, strict=True))
    error = max(max(-v, v - upper[key], abs(v - round(v))) for key, v in point.items())
    for i, sense in rows.items():
        lhs = sum(point[k] * c.get(i, 0) for k, c in columns.items())
        error = max(error, lhs - rhs[i] if sense == "L" else rhs[i] - lhs)
    return max(error, abs(sum(point[k] * c["OBJ"] for k, c in columns.items()) - opt))


def verify(model, opt, solution, objective, source):
    x = [Fraction(v) for v in json.loads(solution)]
    error = max(violation(model, x, opt), abs(Fraction(objective) - opt))
    require(error <= EPS and violation(model, list(map(round, x)), opt) == 0, source)
    return float(error)


def observation(directory, case, mode, rep, path, model, opt):
    folder = directory / f"{mode}.{rep}" / case
    env = dict(s.split("=", 1) for s in (folder / "run.env").read_text().splitlines())
    log = dict(s.split(": ", 1) for s in (folder / "stdout.log").read_text().splitlines()
               if ": " in s)
    require(env["RUN_ENV_SCHEMA"] == "2"
            and env["RUN_CLASS"] == "OK" and env["EXIT"] == "0" and env["SCOPE_APPLIED"] == "1"
            and int(env["EFFECTIVE_LIMIT_BYTES"]) == 12 * 2**30, folder)
    require(log["policy"] == mode and log["threads"] == "1" and log["status"] == "Optimal"
            and Path(log["file"]).resolve() == path.resolve(), folder)
    require(int(log["n_cons"]) == len(model[0])
            and int(log["n_vars"]) == int(log["n_int"]) == len(model[1]), folder)
    error = verify(model, opt, log["solution"], log["objective"], folder)
    row = dict(problem=case, policy=mode, repeat=rep, objective=opt, error=error)
    for name in ("nodes", "lp_iters_total", "node_prop_calls", "node_prop_rows_examined",
                 "node_prop_visited_nnz", "node_propagation_us", "alloc_bytes", "alloc_count"):
        row[name] = int(log[name])
    row["solve_ms"] = log["wall_ms"]
    for name in ("WALL_MS", "PROCESS_MAXRSS_BYTES", "CGROUP_PEAK_BYTES",
                 "CGROUP_PEAK_STATUS", "OOM_KILL", "OOM_KILL_STATUS"):
        row[name.lower()] = env[name]
    row["reported_objective"] = log["objective"]
    row["solution"] = log["solution"]
    return row


def collect(directory, suite):
    stored = {}
    if directory.is_file():
        with directory.open() as file:
            records = list(csv.DictReader(file))
        stored = {(r["problem"], r["policy"], int(r["repeat"])): r for r in records}
        require(len(stored) == len(records) == 36, directory)
    with INDEX.open() as file:
        cases = [s for s in csv.DictReader(file) if s["family"] == "milp"]
    require(len({s["id"] for s in cases}) == len(cases) == 6, INDEX)
    for spec in cases:
        path = suite / Path(spec["path"]).relative_to("mvp")
        model = read_model(path, spec)
        opt = lower_bound(model)
        require(opt == integer(spec["reference"]), path)
        for mode in ("full", "seeded"):
            for rep in range(1, 4):
                if not stored:
                    yield observation(directory, spec["id"], mode, rep, path, model, opt)
                    continue
                row = stored[spec["id"], mode, rep]
                error = verify(model, opt, row["solution"], row["reported_objective"], path)
                require(error == float(row["error"]) and opt == int(row["objective"]), path)
                yield row


if __name__ == "__main__":
    results = list(collect(*map(Path, sys.argv[1:])))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
