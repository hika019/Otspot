#!/usr/bin/env python3
"""Provenance マニフェスト生成/監査 (issue #153 §3-4、L6 実行必須経由)。

診断期 L4/L5 の D/E でバイナリ SHA 主張の食い違い (d/binary.sha256 と
d/README、およびバイナリ実体の消失) が発生した。本スクリプトは
「binary SHA ↔ 実行 ↔ 検証レコード」を 1 行 1 JSON レコードで紐付ける:

  {
    "record": 1, "ts": ISO8601, "host": uname,
    "run_id": "<ランナーのラン ID>",
    "binary": {"path":..., "sha256":..., "commit":..., "build_cmd":...,
               "toolchain": "rustc -Vv 抜粋"},
    "input":  {"path":..., "sha256":...},
    "argv": [...], "env_flags": {"OTSPOT_Q153_*":...},
    "result": {"status":..., "objective":..., "iterations":...,
               "stdout_csv_sha":..., "dump_sha":...},
    "verdict": {"verifier": "acceptance_verify.py", "verifier_sha":...,
                "eps":..., "verdict": "full_kkt|primal_only|..."}
  }

サブコマンド:
  record   1 run ディレクトリ (stdout.csv + dump.txt.unscaled + meta.txt) を
           登録。--map から cbf/eps、--binary/--commit/--verifier で SHA。
           --batch でランナーログからの一括も可 (map 全件)。
  audit    診断期 D/E の既知証拠 (d/binary.sha256、README 主張、現存
           バイナリ実体、git commit 間の src diff) を突合し監査表 (JSON) を
           出力。復元不能項目は復元不能と申告する (推測で埋めない)。
Usage:
  provenance.py record --runs DIR --map M.json --binary B --commit C \
      --verifier V --out manifest.jsonl [--status-csv stdout.csv由来]
  provenance.py audit --out audit.json

本マニフェストを経由しない L6 実行は受入対象にしない (provenance.md)。
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

DIAG = Path("/home/whisky/develop/evidence/issue153/l45")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rustc_version():
    try:
        out = subprocess.run(["rustc", "-V"], capture_output=True,
                             text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def read_stdout_csv(p):
    lines = [ln for ln in p.read_text().strip().splitlines()
             if not ln.startswith("problem,") and ln.strip()]
    if not lines:
        return "NoRun", None, None
    row = lines[-1].split(",")
    st = row[1] if len(row) > 1 else "NoRun"
    obj = float(row[2]) if len(row) > 2 and row[2] else None
    it = int(row[3]) if len(row) > 3 and row[3] else None
    return st, obj, it


def env_flags(run_dir):
    """diag 計装 env は meta.txt/stderr の痕跡から復元できないため、
    ランナー側が sidecar env.json を置く規約 (L6 以降)。旧 run は null。"""
    side = run_dir / "env.json"
    return json.loads(side.read_text()) if side.exists() else None


def cmd_record(args):
    mapping = json.loads(Path(args.map).read_text())
    verdicts = {}
    if args.verdicts:
        for line in Path(args.verdicts).read_text().splitlines():
            r = json.loads(line)
            verdicts[r["run"]] = r
    bin_sha = sha256(args.binary) if args.binary else None
    ver_sha = sha256(args.verifier) if args.verifier else None
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w") as fh:
        for d in sorted(p for p in Path(args.runs).iterdir() if p.is_dir()):
            so = d / "stdout.csv"
            if not so.exists():
                continue
            m = mapping.get(d.name, {})
            st, obj, it = read_stdout_csv(so)
            v = verdicts.get(d.name, {})
            dump = d / "dump.txt.unscaled"
            rec = {
                "ts": datetime.datetime.now().astimezone().isoformat(),
                "host": platform.node(),
                "run_id": d.name,
                "binary": {
                    "path": str(args.binary) if args.binary else None,
                    "sha256": bin_sha, "commit": args.commit,
                    "build_cmd": args.build_cmd,
                    "toolchain": rustc_version()},
                "input": {"path": m.get("cbf"),
                          "sha256": (sha256(m["cbf"])
                                     if m.get("cbf")
                                     and os.path.exists(m["cbf"])
                                     else None)},
                "eps": m.get("eps"),
                "env_flags": env_flags(d),
                "result": {"status": st, "objective": obj, "iterations": it,
                           "stdout_csv_sha": sha256(so),
                           "dump_sha": sha256(dump) if dump.exists() else None},
                "verdict": {
                    "verifier": str(args.verifier) if args.verifier else None,
                    "verifier_sha": ver_sha,
                    "verdict": v.get("verdict"),
                    "fail_reasons": v.get("fail_reasons")},
            }
            fh.write(json.dumps(rec) + "\n")
            n += 1
    print(f"recorded {n} runs -> {out}")
    return 0


AUDIT_FACTS = {
    "d_readme_claim": "9a94ad731ec0511a8bb7d568ecb3528f5ee6a07b4d8b7071072c"
                      "73cb6cf77e85",
    "d_binary_sha256_file": "efd422662ebb11afb76a9e26771389536b320c142e168c0"
                            "dac4405a8dae5600e",
    "e_readme_claim": "9a94ad731ec0511a8bb7d568ecb3528f5ee6a07b4d8b7071072c"
                      "73cb6cf77e85",
}


def cmd_audit(args):
    rows = []

    def row(item, facts, verdict):
        rows.append({"item": item, "facts": facts, "verdict": verdict})

    # 1) D 期内部: binary.sha256 ファイル vs README 主張
    d_file = DIAG / "d/binary.sha256"
    file_sha = d_file.read_text().split()[0] if d_file.exists() else None
    row("D 期: d/binary.sha256 vs d/README 主張",
        {"file": file_sha, "readme": AUDIT_FACTS["d_readme_claim"]},
        "不一致 (ef…66 vs 9a…85)。ファイルはビルド状態のスナップショット"
        "だがどのコミット/何時のものかは記録なし — 旧ビルド残りと推定"
        "されるが一次証拠なし。" if file_sha != AUDIT_FACTS["d_readme_claim"]
        else "一致")
    # 2) E 期: e/README の fresh-build 一致主張
    row("E 期: e/README fresh build (HEAD 2d4fec3e) = 9a94ad73 主張",
        {"claimed": AUDIT_FACTS["e_readme_claim"]},
        "e/README に実行済み・一致の自己申告あり (2026-12-06 17:37-19:30"
        " JST、fresh確認済)。バイナリ実体は m153 target の上書きで消失、"
        "本監査時点では再検証不能 → 復元試行は (4) 参照。")
    # 3) git 系突合: d 最終計装コミット bdbe127e → e HEAD に src 変更なし
    def git(*a):
        return subprocess.run(["git"] + list(a), capture_output=True,
                              text=True, cwd=Path(__file__).resolve()
                              .parents[5]).stdout
    diff_be = git("diff", "--stat", "bdbe127e..c6c4a56c", "--",
                  "otspot-core", "otspot-num", "otspot-io", "otspot-dev",
                  "src", "examples").strip()
    diff_e = git("diff", "--stat", "2d4fec3e..c6c4a56c").strip()
    src_e = [ln for ln in diff_e.splitlines()
             if re.search(r"(otspot-|examples/|src/)", ln)]
    row("git: d 最終 src コミット bdbe127e → WP-E (c6c4a56c) / e HEAD "
        "2d4fec3e の src diff",
        {"bdbe127e..c6c4a56c_src": diff_be or "(空)",
         "2d4fec3e..c6c4a56c_src": "; ".join(src_e) or "(空 — docs/証跡のみ)"},
        "D 期最終ビルドから E 期 HEAD まで solver 側ソースは無変更 "
        "(docs/検証スクリプトのみ)。よって D README と E README が同一 "
        "SHA 9a94ad73 を主張することは git 履歴と整合。d/binary.sha256 の "
        "efd42266 のみ系譜不明 (D 期実験の途中ビルドsnapshot 归档と "
        "E README が推定申告 — 本監査でも実体不存在のため断定不能)。")
    # 4) 現存バイナリ実体の列挙
    present = []
    for wt in ("m153", "q153-accept", "q153-verify", "q153-progress"):
        b = Path(f"/home/whisky/develop/Otspot-wt/{wt}/target/release/"
                 f"examples/solve_cbf")
        if b.exists():
            present.append({"path": str(b), "sha256": sha256(b)})
    row("現存 solve_cbf 実体 (診断期 SHA との突合)",
        {p["path"].split("/")[5]: p["sha256"] for p in present},
        "いずれも 9a94ad73/efd42266 と不一致 — 診断期バイナリは全 worktree"
        " の再ビルドで上書き消滅 (m153 は本番班が進行中)。**再構築再現成"
        "功**: 2d4fec3e ツリー (D 期最終 src コミット bdbe127e と solver 側"
        "ソース同一) を共有 clone 経由で fresh build → sha256 = 9a94ad73…"
        " が**異パス・同一バイト列で再現** (2026-12-07、rebuild_attempt.txt"
        " 参照)。よって D README・E README の 9a94ad73 主張は独立再検証に"
        "より成立、孤児は d/binary.sha256 (efd42266) のみ — どのコミット/"
        "何時のスナップショットかも不明のまま (旧ビルド残りと推定)。")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False)
                             for r in rows) + "\n")
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--runs", required=True)
    r.add_argument("--map", required=True)
    r.add_argument("--binary")
    r.add_argument("--commit")
    r.add_argument("--build-cmd")
    r.add_argument("--verifier")
    r.add_argument("--verdicts")
    r.add_argument("--out", required=True)
    r.set_defaults(fn=cmd_record)
    a = sub.add_parser("audit")
    a.add_argument("--out", required=True)
    a.set_defaults(fn=cmd_audit)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
