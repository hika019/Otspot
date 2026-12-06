#!/usr/bin/env python3
"""E-4 置換入力生成 (元/行のみ/列のみ/同時)。

切り出し方式: progress の perm_scale_check.py は所在確認できなかったため、
main (diag/issue153-progress 由来・main HEAD 同内容 SHA 73b51d44) の
scripts/cbflib.py の原語そのものを再現使用:
  rng = random.Random(seed); rmap = cone_respecting_row_perm(doc, rng);
  cmap = col_perm(doc, rng)  ← apply_permutation と同一の rng 逐次消費。
  both = cbflib.apply_permutation(doc, seed) と、行のみ/列のみは同一
  (rmap, cmap) の片側適用。both == (row∘col) 突合を assert する。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cbflib  # noqa: E402


def gen(input_cbf, outdir, seed):
    doc = cbflib.parse_cbf_text(Path(input_cbf).read_text())
    import random
    rng = random.Random(seed)
    rmap = cbflib.cone_respecting_row_perm(doc, rng)
    cmap = cbflib.col_perm(doc, rng)
    base = Path(input_cbf).stem
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    # row only
    d_row = cbflib._clone(doc)
    d_row.a_coord = {(rmap[r], c): v for (r, c), v in doc.a_coord.items()}
    d_row.b_coord = {rmap[r]: v for r, v in doc.b_coord.items()}
    # col only
    d_col = cbflib._clone(doc)
    d_col.a_coord = {(r, cmap[c]): v for (r, c), v in doc.a_coord.items()}
    d_col.obj_a = {cmap[v]: c for v, c in doc.obj_a.items()}
    # both (cbflib 本体)
    d_both = cbflib.apply_permutation(doc, seed)
    # 同時 == 行のみ→列のみ の合成であること (置換の可換性ではなく、
    # apply_permutation が (r,c)->(rmap[r],cmap[c]) の逐点写像であることから
    # 行→列の順で合成しても同一):
    d_seq = cbflib._clone(d_row)
    d_seq.a_coord = {(r, cmap[c]): v for (r, c), v in d_row.a_coord.items()}
    d_seq.obj_a = {cmap[v]: c for v, c in d_row.obj_a.items()}
    assert d_both.a_coord == d_seq.a_coord and d_both.b_coord == d_seq.b_coord \
        and d_both.obj_a == d_seq.obj_a, "both != row-then-col composition"
    for tag, d in (("raw", doc), ("row", d_row), ("col", d_col),
                   ("both", d_both)):
        name = f"{base}-{tag}-{seed}"
        p = outdir / f"{name}.cbf"
        p.write_text(cbflib.emit_cbf(
            d, header_comment=f"WP-E permutation cond={tag} seed={seed}"))
        # 構造健全性 (錐構造は置換で不変)
        errs = cbflib.check_cbf_structure(cbflib.parse_cbf_text(
            p.read_text()))
        assert not errs, errs
        print(name)
    return rmap, cmap


if __name__ == "__main__":
    inp, outdir, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    rmap, cmap = gen(inp, outdir, seed)
    # マップを JSON で保存 (dump の元座標復元用)
    import json
    json.dump({"rmap": rmap, "cmap": cmap},
              open(Path(outdir) / f"{Path(inp).stem}-{seed}-maps.json", "w"))
