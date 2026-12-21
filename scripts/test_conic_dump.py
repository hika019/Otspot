"""Check the real solve_cbf dump layout against two analytic optima."""

import argparse
import math
from pathlib import Path
import subprocess
import tempfile

from conic_verify import verify_certificate


# 2uv >= w², v=w=1 implies u>=1/2. Equality multipliers must survive the dump.
ROTATED = """VER 3
OBJSENSE MIN
VAR 3 1 QR 3
CON 2 1 L= 2
OBJACOORD 1
0 1
ACOORD 2
0 1 1
1 2 1
BCOORD 2
0 -1
1 -1
"""

# MAX and a nonzero offset distinguish the CSV objective from the internal one.
UPPER = """VER 3
OBJSENSE MAX
VAR 1 1 F 1
CON 1 1 L- 1
OBJACOORD 1
0 1
OBJBCOORD 10
ACOORD 1
0 0 1
BCOORD 1
0 -5
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    eps = 1e-8
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, text, expected in [("rotated", ROTATED, 0.5), ("upper", UPPER, 15)]:
            cbf = root / f"{name}.cbf"
            cbf.write_text(text)
            proc = subprocess.run(
                [args.binary.resolve(), "--eps", str(eps), "--dump", root, cbf],
                text=True, capture_output=True, check=True, timeout=30)
            row, = [line.split(",") for line in proc.stdout.splitlines()
                    if line.startswith(name + ",")]
            value = float(row[2])
            assert math.isclose(value, expected, abs_tol=eps, rel_tol=eps), row
            dump = root / name / "dump.txt.unscaled"
            if name == "rotated":
                # MIN without an offset leaves the internal objective unchanged.
                header = dump.read_text().splitlines()[0]
                fields = dict(item.split("=", 1) for item in header.split()[2:])
                assert value == float(fields["obj"]), (row[2], fields["obj"])
            result = verify_certificate(cbf, dump,
                                        status=row[1], objective=value, eps=eps)
            assert result["verified"], (result, proc.stderr)
            print(f"[ok] {name}: {value}")


if __name__ == "__main__":
    main()
