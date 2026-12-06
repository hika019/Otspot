#!/usr/bin/env python3
"""E-4: 置換空間の dump を元座標へ写して検証可能 run ディレクトリを作る。

dump.txt.unscaled の (x, s, z) を行/列マップの逆方向 (old -> new) で再並べ。
写像は純置換 (和・丸めなし) なので数値は一切変わらない。
Usage: remap_dump.py RUN_DIR MAPS_JSON ORIG_CBF OUT_DIR
OUT_DIR に stdout.csv をコピーし、dump.txt.unscaled を元座標版で置く。
"""
import json
import shutil
import sys
from pathlib import Path

run, maps, orig_cbf, out = map(Path, sys.argv[1:5])
cond = sys.argv[5] if len(sys.argv) > 5 else "both"
maps_d = json.loads(maps.read_text())
n_cols, n_rows = len(maps_d["cmap"]), len(maps_d["rmap"])
if cond == "both":
    rmap, cmap = maps_d["rmap"], maps_d["cmap"]
elif cond == "row":      # 列は無置換
    rmap, cmap = maps_d["rmap"], list(range(n_cols))
elif cond == "col":      # 行は無置換
    rmap, cmap = list(range(n_rows)), maps_d["cmap"]
elif cond == "raw":
    rmap, cmap = list(range(n_rows)), list(range(n_cols))
else:
    raise SystemExit(f"unknown cond {cond}")

lines = run.joinpath("dump.txt.unscaled").read_text().splitlines()
header = lines[0]
out_blocks = [header]
i = 1
while i < len(lines):
    cnt_tag = lines[i].split()
    assert cnt_tag[0] == '@@', f"unexpected tag line {cnt_tag}"
    tag = cnt_tag[1]
    vals = lines[i + 1].split()
    n, m = len(cmap), len(rmap)
    if tag in ('x', 's', 'z') or len(vals) == n + m:
        assert len(vals) in (0, n, n + m), (
            f"tag {tag} len {len(vals)} not n/n+m={n}/{n + m}")
        if len(vals) == n + m:
            new = [None] * (n + m)
            for j in range(n):
                new[j] = vals[cmap[j]]
            for r in range(m):
                new[n + r] = vals[n + rmap[r]]
            vals = new
        elif len(vals) == n:  # x ベクトルは列マップのみ
            vals = [vals[cmap[j]] for j in range(n)]
    out_blocks.append(" ".join(cnt_tag))
    out_blocks.append(" ".join(vals))
    i += 2
out.mkdir(parents=True, exist_ok=True)
(out / "dump.txt.unscaled").write_text("\n".join(out_blocks) + "\n")
shutil.copy(run / "stdout.csv", out / "stdout.csv")
(out / "orig_cbf.txt").write_text(str(orig_cbf) + "\n")
print(f"remapped {run.name} -> {out.name}")
