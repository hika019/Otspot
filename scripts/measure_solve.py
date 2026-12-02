#!/usr/bin/env python3
"""measure_solve.py — 1 solve を systemd-run --user scope 内で走らせ、peak RSS
と終了分類を sidecar (run.env) に残す最小ランナー (issue 121 計測 MVP)。

なぜ外側 scope: worker scope (MemoryMax=4GiB) の memcg-OOM で solve が偽
SIGTERM する事故を避けるため、計測対象より大きい MemoryMax の専用 scope で
実行する (run_head.sh 先例の cgroup v2 memory.peak パターン)。scope は
MemorySwapMax=0 (swap 無効) で attach — swap 許可は MemoryMax 超過を swap
退避させて OOM 分類を緩めるため (README-measure-mvp.md の互換注記参照)。

peak RSS の二重取得:
  1) cgroup v2 memory.peak の生存中ポーリング (run_head.sh 実証パターン)。
     --collect は単位消滅と同時に cgroup を除去するため、高速 solve では
     サンプル窗に一度も入らないことがある。
  2) wait4 経由の rusage (resource.getrusage(RUSAGE_CHILDREN).ru_maxrss)。
     カーネルが高水位を保持するので、サンプルに失敗しても solve ツリー
     (timeout ラッパ + solver) の最大 RSS が確定値として取れる。
  採用値は max(1, 2) で、PEAK_SOURCE に由来を残す (1 だけの時 cgroup、
  2 で挽回したら rusage)。

終了分類 (JSONL run_class と 1:1、timeout/OOM を "CRASH" に潰さない):
  124               -> EXTERNAL_TIMEOUT (外部 timeout の SIGTERM)
  137 + (oom_kill>0 or peak>=95% MemoryMax) -> MEMCG_OOM
  137 (その他)       -> KILLED_UNKNOWN
  非0               -> CRASH / 0 -> OK (成否は solver status 側で判定)

Usage:
  scripts/measure_solve.py --run-dir DIR --unit-name NAME [--mem-max 12G]
      [--ext-timeout SEC] [--poll-interval 0.02] -- CMD...
出力: DIR/stdout.log, DIR/stderr.log, DIR/run.env (KEY=VALUE)。
戻り値: 計測対象コマンドの終了コードを素通し。
"""
from __future__ import annotations

import argparse
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

CGROOT_TMPL = ("/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service"
               "/app.slice/{unit}.scope")


def read_cgroup_peak(cgroot: Path) -> int:
    try:
        return int((cgroot / "memory.peak").read_text().strip())
    except (OSError, ValueError):
        # --collect は単位消滅と同時に cgroup を除去する。除去直後の読取は
        # ENOENT だけでなく ENODEV (No such device) になり得るため OSError
        # 全体を非観測 (0) として扱う (rusage 側がフォールバック)。
        return 0


def read_oom_kill(cgroot: Path) -> int | None:
    """cgroup の oom_kill カウンタ。読めなければ None (0 埋めしない)。

    単位消滅直後は ENOENT でなく ENODEV になり得る (CI runner で実測)。
    cgroup 読取系の OSError 全体を「観測不能」として None に写像する
    (OOM 分類は exit code / oom_kill 併記契約側が担保、null 規律に従う)。
    """
    try:
        for line in (cgroot / "memory.events").read_text().splitlines():
            if line.startswith("oom_kill"):
                return int(line.split()[1])
    except (OSError, ValueError):
        return None
    return None


def iec_bytes(spec: str) -> int:
    mult = {"K": 1024, "M": 1024**2, "G": 1024**3}
    spec = spec.strip().upper()
    if spec and spec[-1] in mult:
        return int(float(spec[:-1]) * mult[spec[-1]])
    return int(spec)


_SCOPE_OK: bool | None = None


def user_scope_available() -> bool:
    """`systemd-run --user --scope` がこの環境で動くか (一度だけ確認)。"""
    global _SCOPE_OK
    if _SCOPE_OK is None:
        try:
            r = subprocess.run(
                ["systemd-run", "--user", "--scope", "--collect",
                 "--unit", f"mmvp-probe-scope-{os.getpid()}", "true"],
                capture_output=True, timeout=15)
            _SCOPE_OK = r.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            _SCOPE_OK = False
    return _SCOPE_OK


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--unit-name", required=True)
    ap.add_argument("--mem-max", default="12G")
    ap.add_argument("--ext-timeout", default=None)
    ap.add_argument("--poll-interval", type=float, default=0.02)
    args, cmd = ap.parse_known_args()
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("measure_solve.py: no command after --", file=sys.stderr)
        return 2

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    uid = os.getuid()
    # PID を接尾して unit 名衝突 (同名 transient scope の残存/fragment) で
    # "already loaded" 失敗する race を構造的に排除する。
    unit = f"{args.unit_name}-{os.getpid()}"
    cgroot = Path(CGROOT_TMPL.format(uid=uid, unit=unit))

    full = ["systemd-run", "--user", "--scope", "--collect",
            "--unit", unit,
            "-p", f"MemoryMax={args.mem_max}",
            # MemorySwapMax=0: swap を有効にすると (1G でも) MemoryMax 超過が
            # swap に逃げて MEMCG_OOM 分類が緩む (実測: 1G cap 下で footprint
            # 1.5G が生存 exit 0)。超過を即座の cgroup kill にする。
            "-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue"]
    if not user_scope_available():
        # CI runner 等の user manager 不在環境: scope なしで直接実行に降格する。
        # peak は rusage で取れるため peak 計測は有効のまま (memcg 保護だけ
        # 失われ、memcg 由来の分類 (oom_kill/95%判定) は発火しない)。
        full = []
    if args.ext_timeout:
        full += ["timeout", "-k", "10", str(args.ext_timeout)]
    full += cmd

    # RUSAGE_CHILDREN の ru_maxrss はこのプロセスが wait した全子最高値の
    # 高水位。ランナーは 1 solve 1 プロセスなので差分ではなく最大値を採る。
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    stdout_f = (run_dir / "stdout.log").open("wb")
    stderr_f = (run_dir / "stderr.log").open("wb")
    t0 = time.perf_counter()
    proc = subprocess.Popen(full, stdout=stdout_f, stderr=stderr_f)

    peak = 0
    oom_kill = 0
    oom_seen = False  # memory.events を一度でも読めたか (読めなければ null 出力)
    while proc.poll() is None:
        p = read_cgroup_peak(cgroot)
        if p > peak:
            peak = p
        o = read_oom_kill(cgroot)
        if o is not None:
            oom_seen = True
            oom_kill = max(oom_kill, o)
        time.sleep(args.poll_interval)
    # --collect 除去との競合: 終了直後も数回試みる。
    for _ in range(10):
        p = read_cgroup_peak(cgroot)
        if p > peak:
            peak = p
        o = read_oom_kill(cgroot)
        if o is not None:
            oom_seen = True
            oom_kill = max(oom_kill, o)
        time.sleep(0.01)
    wall_ms = int((time.perf_counter() - t0) * 1000)
    exit_code = proc.returncode
    stdout_f.close()
    stderr_f.close()

    rusage_peak = max(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                      r0.ru_maxrss) * 1024
    peak_source = "cgroup"
    if rusage_peak > peak:
        # 「cgroup 側が一度も読めなかった (=0)」は上書き前の値で判定する。
        # 上書き後の peak は rusage_peak (>0) なので後者は dead 分岐だった。
        peak_source = "rusage" if peak == 0 else "rusage>cgroup"
        peak = rusage_peak

    mem_max_bytes = iec_bytes(args.mem_max)
    run_class = "OK"
    # Popen はシグナル kill を負値 (SIGKILL なら -9) で返すため、shell 系の
    # 137 と両方受け取る (external `timeout` は 124 で child を代表する)。
    sigkilled = exit_code in (137, -9)
    if exit_code == 124:
        run_class = "EXTERNAL_TIMEOUT"
    elif sigkilled:
        if (oom_kill or 0) > 0 or (mem_max_bytes > 0 and peak * 20 >= mem_max_bytes * 19):
            run_class = "MEMCG_OOM"
        else:
            run_class = "KILLED_UNKNOWN"
    elif exit_code != 0:
        run_class = "CRASH"
    if run_class == "OK" and (oom_kill or 0) > 0:
        run_class = "MEMCG_OOM"

    env = [
        f"EXIT={exit_code}",
        f"RUN_CLASS={run_class}",
        f"WALL_MS={wall_ms}",
        f"PEAK_BYTES={peak}",
        f"PEAK_SOURCE={peak_source}",
        f"OOM_KILL={oom_kill if oom_seen else ''}",
        f"MEM_MAX={args.mem_max}",
        f"MEM_MAX_BYTES={mem_max_bytes}",
        f"EXT_TIMEOUT={args.ext_timeout or ''}",
        "CMD=" + " ".join(map(str, cmd)),
    ]
    (run_dir / "run.env").write_text("\n".join(env) + "\n")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
