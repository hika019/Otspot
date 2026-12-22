#!/usr/bin/env python3
"""run_metamorphic.py — metamorphic 検証ランナー (issue 132)。

同一問題を (a) 複数 seed、(b) 行・列の円錐保存置換、(c) 係数 scale
(目的関数 alpha 倍 / 制約行 alpha 倍) で変換し、otspot の optimum が
予測変換に従うかを検証する。予測は「オラクル manifest の基準値」から立てる:

| 変換            | 予測 optimum            | 根拠 |
|-----------------|------------------------|------|
| blockperm      | 基準値と同一            | CON ブロック順を反転 |
| perm (行・列)   | 基準値と同一            | 円錐保存置換は same-set |
| objscale(alpha) | alpha × 基準値          | 目的関数の線形 scaler |
| rowsscale(alpha)| 基準値と同一            | K は錐なので alpha(a·x+b) in K ⟺ a·x+b in K |
| seed            | 各 seed は各自のオラクル値 | seed 間の数値安定性 (生成 seed に解が依存しない) |

seed 変換は「同一問題の別表現」ではない (別-instance) ので、予測は
seed 横断で同じ optimum ではなく「全 seed が各自の独立オラクル値と一致する」
ことになる。この解釈は README-bench-infra.md に明示する。

変換はスクリプト側 (cbflib) で行い、変換後 CBF にも独立オラクル (cvxpy) を
走らせて二重に検証する: otspot と予測値の一致だけでなく、変換後ファイルの
オラクル値自体が予測変換に等しいことも確認する (harness 側のバグを分離)。
変換後オラクルが値を返さなかった場合は OK と見なさず UNVERIFIED として
exit 1 (無検証を 100% OK にしない — PR#151 P2-3)。明示的な
--skip-variant-oracle のみ SKIPPED としてサマリに開示し exit 0 のまま。
変換自体が入力を拒否した場合 (VAR 側 Q/QR 円錐 + perm、PR#151 N2) や
変換後構造が不正な場合も黙って除外せず TRANSFORM_REJECTED の失敗として
計上し exit に反映する (検証 0 件の green exit 不可)。

Usage:
  python3 scripts/run_metamorphic.py --suite-root data/conic_bench \
      --out-root bench_results/metamorphic --max-scale 10000 \
      --transforms perm,objscale2,objscale0.5,rowsscale2,rowsscale0.5 \
      --jobs 4 --timeout 120
出力: JSONL (1 変換 1 行) + md サマリ (FAIL 一覧)。
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cbflib import (emit_cbf, parse_cbf_text, apply_permutation,
                    reverse_constraint_blocks, scale_objective, scale_rows, check_cbf_structure,
                    has_var_side_cones, CbfError)  # noqa: E402
from conic_harness import (classify, default_binary, binary_provenance,
                           parse_runner_args, solve_one)  # noqa: E402
import gen_conic_bench as gcb  # オラクル関数の再利用  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

# alpha は named const (2 倍 / 0.5 倍 — issue 指定。相互に逆変換なので
# 片系の scale 誤りが対で検出できる)。
SCALE_UP = 2.0
SCALE_DOWN = 0.5


def build_variants(doc, base_name: str, transforms: list[str], seed: int):
    """変換済みの文書と逆変換用の実パラメータを対で返す。"""
    out = []
    for tr in transforms:
        if tr == "perm":
            # 生成用 seed とは別系列で置換する。
            actual_seed = 9_000_000 + seed
            out.append((f"{base_name}__perm", apply_permutation(doc, seed=actual_seed),
                        {"permutation_seed": actual_seed}))
        elif tr == "blockperm":
            out.append((f"{base_name}__blockperm", reverse_constraint_blocks(doc),
                        {"reverse_blocks": True}))
        elif tr in ("objscale2", "objscale0.5"):
            suffix, alpha = ("2", SCALE_UP) if tr == "objscale2" else ("05", SCALE_DOWN)
            out.append((f"{base_name}__objx{suffix}", scale_objective(doc, alpha),
                        {"objective_scale": alpha}))
        elif tr in ("rowsscale2", "rowsscale0.5"):
            suffix, alpha = ("2", SCALE_UP) if tr == "rowsscale2" else ("05", SCALE_DOWN)
            out.append((f"{base_name}__rowx{suffix}", scale_rows(doc, alpha),
                        {"row_scale": alpha}))
        else:
            raise SystemExit(f"unknown transform {tr!r}")
    return out


def _rejected_record(vname: str, reason: str, result: str) -> dict:
    """変換が入力自体を reject / 変換後構造が不正な場合の失敗記録。

    黙って continue で落とすと jobs が減り、全件拒否なら検証 0 件で
    green exit になり得る (PR#151 P2-3 の教訓)。harness_prediction_check
    =TRANSFORM_REJECTED の失敗記録として JSONL/md/exit に残す。"""
    return {"problem": vname, "base": vname.split("__")[0],
            "family": None, "scale": None, "seed": None,
            "predicted_objective": None, "factor": None,
            "variant_oracle": None, "variant_oracle_status": "not_run",
            "harness_prediction_check": "TRANSFORM_REJECTED",
            "reject_reason": reason,
            "known_objective": None, "result": result}


def cmd_run(args: argparse.Namespace) -> int:
    verify = getattr(args, "verify_certificate", False)
    suite = Path(args.suite_root)
    out_root = Path(args.out_root)
    derived = out_root / "derived"
    derived.mkdir(parents=True, exist_ok=True)
    for stale in derived.glob("*.cbf"):
        stale.unlink()
    manifest = json.loads((suite / "manifest.json").read_text())
    tol_rel = max(args.obj_tol_rel, manifest["crosscheck"]["tol_rel"])
    tol_abs = max(args.obj_tol_abs, manifest["crosscheck"]["tol_abs"])
    binary = Path(args.binary) if args.binary else default_binary()
    if not binary.exists():
        print(f"[metamorphic] binary not found: {binary}", file=sys.stderr)
        return 2
    prov = binary_provenance(binary, REPO)
    transforms = [t.strip() for t in args.transforms.split(",") if t.strip()]
    if verify and not transforms:
        print("[metamorphic] no transforms selected for certificate verification", file=sys.stderr)
        return 2
    bases = [p for p in manifest["problems"]
             if p["scale"] <= args.max_scale
             and p["seed"] in {int(s) for s in args.seeds.split(",")}
             and p["objective"] is not None]
    if not bases:
        print("[metamorphic] no eligible base problems (need objective, "
              f"scale <= {args.max_scale})", file=sys.stderr)
        return 2
    print(f"[metamorphic] {len(bases)} base problems × {len(transforms)} "
          f"transforms; binary sha256={str(prov['sha256'])[:12]}…")

    # 変換文書の展開と変換後オラクル (harness 側検証)。reject/構造不正は
    # 黙って落とさず失敗記録にする (_rejected_record、PR#151 N2)。
    jobs = []
    pre_records: list[dict] = []
    for p in bases:
        text = (suite / p["file"]).read_text()
        doc = parse_cbf_text(text)
        for tr in transforms:
            try:
                variants = build_variants(doc, p["problem"], [tr], p["seed"])
            except CbfError as exc:
                # 入力ドメインの reject (VAR 側円錐 + perm) だけ失敗記録に
                # 化かし、内部エラーの偽装隠しにしない。
                if not has_var_side_cones(doc):
                    raise
                print(f"[metamorphic] {p['problem']}__{tr}: REJECT {exc}",
                      file=sys.stderr)
                pre_records.append(_rejected_record(
                    f"{p['problem']}__{tr}", str(exc),
                    "TRANSFORM_UNSUPPORTED_INPUT"))
                continue
            for vname, ndoc, transform in variants:
                errs = check_cbf_structure(ndoc)
                if errs:
                    print(f"[metamorphic] {vname}: STRUCT {errs}",
                          file=sys.stderr)
                    pre_records.append(_rejected_record(
                        vname, "; ".join(errs), "STRUCT_INVALID"))
                    continue
                vpath = derived / f"{vname}.cbf"
                vpath.write_text(emit_cbf(
                    ndoc, header_comment=f"metamorphic {vname}"))
                jobs.append((p, vname, vpath, transform))

    measure_solve = HERE / "measure_solve.py"

    def run_one(job) -> dict:
        p, vname, vpath, transform = job
        factor = transform.get("objective_scale", 1.0)
        predicted = p["objective"] * factor
        rec = solve_one(name=vname, cbf=vpath, binary=binary,
                        measure_solve=measure_solve,
                        run_root=out_root / "runs",
                        unit_prefix="cnmeta", mem_max=args.mem_max,
                        ext_timeout=args.timeout, eps=args.eps,
                        verify_certificate=verify, original=suite / p["file"],
                        **transform)
        if verify:
            rec["transform"] = transform
        cls, rel = classify(rec, predicted, tol_rel, tol_abs)
        # harness 検証の状態は 5 値 (PR#151 P2-3 / N2):
        #   OK                         変換後オラクルが予測変換と一致
        #   HARNESS_PREDICTION_MISMATCH 変換後オラクルが予測変換と不一致
        #   UNVERIFIED                 オラクルが値を返さなかった (cvxpy 欠損/
        #                              solve 失敗/time limit) — 無検証を OK に
        #                              見せない。exit 1 対象。
        #   SKIPPED                    --skip-variant-oracle の明示指定のみ。
        #                              サマリに件数を開示し exit には含めない。
        #   TRANSFORM_REJECTED         変換自体が入力を拒否・構造不正で検証
        #                              不能 (VAR 側円錐 + perm 等)。失敗として
        #                              exit 1 対象 (0 件 green 化の穴を塞ぐ)。
        if args.skip_variant_oracle:
            oracle_val, oracle_st, harness_state = None, "skipped", "SKIPPED"
        else:
            oracle_val, oracle_st, _ = gcb.oracle_objective(
                parse_cbf_text(vpath.read_text()), args.oracle_time_limit)
            if oracle_val is None:
                harness_state = "UNVERIFIED"
            else:
                # predicted==0 は分母 1.0 で絶対差比較 (旧実装の「0 のとき
                # 評価を黙ってスキップ」は無検証 OK の穴だったので撤去)。
                orel = abs(oracle_val - predicted) / max(1.0, abs(predicted))
                harness_state = ("OK" if orel <= max(tol_rel * 10, 1e-6)
                                 else "HARNESS_PREDICTION_MISMATCH")
        rec.update({"problem": vname, "base": p["problem"],
                    "family": p["family"], "scale": p["scale"],
                    "seed": p["seed"], "predicted_objective": predicted,
                    "factor": factor,
                    "variant_oracle": oracle_val,
                    "variant_oracle_status": oracle_st,
                    "harness_prediction_check": harness_state,
                    "known_objective": p["objective"],
                    "obj_rel_err": rel, "result": cls})
        print(f"[metamorphic] {vname}: {cls} "
              f"(harness={harness_state})", file=sys.stderr)
        return rec

    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        solve_records = list(pool.map(run_one, jobs))
    if verify:
        for rec in pre_records:
            rec["certificate"] = {
                "verified": False, "reason": rec["result"],
                "metrics": {}, "eps": float(args.eps)}
    records = pre_records + solve_records

    # seed metamorphic: 基準 suite 自体は run_conic_sweep が覆盖済みだが、
    # 「全 seed が各自オラクルと一致」をここで再主張できる (--include-base)。
    header = {
        "_meta": {"generated_by": "scripts/run_metamorphic.py (issue 132)",
                  "binary": prov,
                  "transforms": transforms,
                  "options": {"eps": args.eps, "verify_certificate": verify,
                              "ext_timeout_s": args.timeout,
                              "jobs": args.jobs, "obj_tol_rel": tol_rel,
                              "obj_tol_abs": tol_abs}},
    }
    jsonl = Path(args.jsonl)
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    with jsonl.open("w") as f:
        f.write(json.dumps(header, ensure_ascii=False) + "\n")
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=not verify) + "\n")

    by_class: dict[str, int] = {}
    by_tr: dict[str, dict] = {}
    harness_counts: dict[str, int] = {}
    fails = []
    for r in records:
        tr = r["problem"].split("__")[-1]
        by_class[r["result"]] = by_class.get(r["result"], 0) + 1
        h = r["harness_prediction_check"]
        harness_counts[h] = harness_counts.get(h, 0) + 1
        g = by_tr.setdefault(tr, {"n": 0, "ok": 0})
        g["n"] += 1
        g["ok"] += (r["result"] == "OK")
        # SKIPPED (明示 skip) は FAIL ではないが、UNVERIFIED (暗黙のオラクル
        # 欠損/失敗) は「検証されていない」ので FAIL として exit 1 (P2-3)。
        if r["result"] != "OK" or h not in ("OK", "SKIPPED"):
            fails.append((r["problem"], r["result"], h))
    n_unverified = harness_counts.get("UNVERIFIED", 0)
    n_skipped = harness_counts.get("SKIPPED", 0)
    lines = [f"# metamorphic summary ({time.perf_counter() - t0:.1f}s, "
             f"jobs={args.jobs})",
             "", f"- base: {len(bases)} 問題 × transform {transforms}",
             f"- harness 検証状態: {json.dumps(harness_counts, ensure_ascii=False)}"
             " (OK/MISMATCH/UNVERIFIED/SKIPPED/TRANSFORM_REJECTED。"
             "UNVERIFIED>0 と TRANSFORM_REJECTED は exit 1; SKIPPED は"
             " --skip-variant-oracle 明示の開示のみ、exit 対象外)",
             f"- 変換換算オラクル一致 (harness 検証) 対象: "
             f"{sum(1 for r in records if r['variant_oracle'] is not None)} / "
             f"{len(records)}  unverified={n_unverified} skipped={n_skipped}",
             "", "| transform | n | OK | OK率 |", "|---|---|---|---|"]
    for tr in sorted(by_tr):
        g = by_tr[tr]
        lines.append(f"| {tr} | {g['n']} | {g['ok']} | "
                     f"{100.0 * g['ok'] / g['n']:.0f}% |")
    lines += ["", "分類内訳: " + json.dumps(by_class, ensure_ascii=False),
              "", "FAIL 一覧 (otspot≠予測 / harness 予測≠オラクル / "
              "UNVERIFIED / 変換拒否・構造不正):"]
    lines += [f"- {p}: otspot={c} harness={h}" for p, c, h in fails] or \
        ["- (なし)"]
    table = "\n".join(lines) + "\n"
    if args.table_out:
        Path(args.table_out).write_text(table)
    print(table)
    print(f"JSONL: {jsonl}")
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite-root", default="data/conic_bench")
    ap.add_argument("--out-root", default="bench_results/metamorphic")
    ap.add_argument("--jsonl", default="bench_results/metamorphic.jsonl")
    ap.add_argument("--table-out", default="bench_results/metamorphic.md")
    ap.add_argument("--transforms",
                    default="perm,objscale2,objscale0.5,rowsscale2,rowsscale0.5")
    ap.add_argument("--max-scale", type=int, default=10000,
                    help="基準問題の規模上限 (変換数は規模に反比例して膨らむ)")
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--eps", default="1e-6")
    ap.add_argument("--mem-max", default="12G")
    ap.add_argument("--binary", default=None)
    ap.add_argument("--obj-tol-rel", type=float, default=1e-5)
    ap.add_argument("--obj-tol-abs", type=float, default=1e-8)
    ap.add_argument("--skip-variant-oracle", action="store_true",
                    help="変換後ファイルの cvxpy 再検証を省略 (速走)")
    ap.add_argument("--oracle-time-limit", type=float, default=120.0)
    return cmd_run(parse_runner_args(ap))


if __name__ == "__main__":
    sys.exit(main())
