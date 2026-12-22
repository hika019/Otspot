#!/usr/bin/env python3
"""measure_solve.py — 1 solve を systemd-run --user scope 内で走らせ、計測契約
v2 (issue 156) の sidecar (run.env, RUN_ENV_SCHEMA=2) を残すランナー。

v1 (issue 121 MVP) からの契約変更 — 性能・メモリ評価の基準ハーネスの
正当性修正であり、v1 の生成器・計装・オラクルは変更しない:

1. 時間: 終了検出は fork した測量子プロセスの blocking waitpid (イベント
   駆動)。v1 のような終了後の sleep ループを持たず、WALL_MS は
   spawn→reap のプロセス wall のみを意味する。終了後の収集 (sampler
   join・cgroup 最終読取・rusage・report 書込) は MEASUREMENT_OVERHEAD_MS、
   ランナー全体の wall (fork・report 受領・run.env 書込) は
   HARNESS_TOTAL_MS として求解時間と分離して記録する。
2. メモリ: cgroup charge peak (memory.peak。file cache 等を含む) と
   プロセスツリー RSS 高水位 (RUSAGE_CHILDREN.ru_maxrss) は別の物理量
   なので max を取らず CGROUP_PEAK_BYTES / PROCESS_MAXRSS_BYTES に分離。
   互換フィールド PEAK_BYTES は PROCESS_MAXRSS_BYTES の値のみに入る
   (PEAK_SOURCE は定数 "process-maxrss")。異なる指標の max を
   peak_rss と呼ぶ契約は v2 では廃止。
3. 混入排除: rusage 計測は fork 専用の子で行う。Linux では fork 直後の
   子プロセスの RUSAGE_CHILDREN は 0 から始まり own subtree のみ蓄積
   される (実測 proven: /tmp/opencode 実験)。v1 は user-scope probe
   (`systemd-run true`。実測 11.25 MiB) が同じプロセスの RUSAGE_CHILDREN
   高水位に混入し、no-op solve の「peak」を押し上げた。ただし ru_maxrss
   は fork 時の親高水位を exec 経由で伝播するので (同じく実測 proven)、
   PROCESS_MAXRSS_BYTES は「対象ツリーの RSS 高水位 ∪ 測量子自身の
   footprint」の上界。runner 由来の下駄は測量子 footprint (~10 MiB 台) に
   有界化され、対象がそれより大きい実 solve では対象の値そのもの。
4. OOM 分類: 適用されていない制限で OOM と断定しない。MEMCG_OOM は
   memory.events の oom_kill カウンタ実測があるときだけ。カウンタ無く
   scope 適用下の実測で memory.events の oom (OOM 発火) / max (hard limit
   衝突) カウンタ ≥1、または memory.max read-back + reclaim 不能 charge
   (anon+shmem。読めなければ charge peak) が limit の 95% 以上なら
   MEMCG_OOM_SUSPECTED (推定)。timeout -k の kill-after 期待時刻到達
   (deadline 到達) だけが証拠なら EXTERNAL_TIMEOUT_KILL。両方成立 (真の
   区別不能) や証拠不足は KILLED_UNKNOWN に留め、断定しない。

scope 消滅後も実行専用の親 slice を保持し、階層集計された memory.events と
memory.peak および子と同じ制限を設定した memory.max を終了後に回収する。
子 scope の実行中サンプリングは継続し、slice 作成失敗時は子の計器のみを使う。
slice の起動・停止時間は HARNESS_TOTAL_MS のみに含む。

終了分類 (run_class。外部失敗を CRASH に潰さない。SIGKILL は
(1) oom_kill カウンタ実測 → MEMCG_OOM、(2) 終了後の最終観測で oom_kill=0
→ memcg kill を確定的に否定 (deadline 到達なら EXTERNAL_TIMEOUT_KILL、
さもなくば KILLED_UNKNOWN)、(3) deadline 到達 — near-limit と同時成立は
KILLED_UNKNOWN、単独なら EXTERNAL_TIMEOUT_KILL、(4) oom / max カウンタ
実測または near-limit 証拠 → MEMCG_OOM_SUSPECTED、(5) 証拠不足
→ KILLED_UNKNOWN の順で証拠に基づき決める。124 は timeout wrapper
実在時のみ EXTERNAL_TIMEOUT。wrapper 下での終了コード意味論は実測
マトリクス (issue 156 記録) に従う: deadline で TERM 死 → 124、
TERM 無視 → kill-after KILL で 137、child が期限前にシグナル死 →
128+sig を素通し)。

Usage:
  scripts/measure_solve.py --run-dir DIR --unit-name NAME [--mem-max 12G]
      [--ext-timeout SEC] [--kill-after SEC] [--poll-interval 0.02]
      [--no-scope] -- CMD...
出力: DIR/stdout.log, DIR/stderr.log, DIR/run.env (KEY=VALUE)。
戻り値: 計測対象コマンドの終了コードを素通し (内部失敗は 2)。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import select
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

CGROOT_TMPL = ("/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service"
               "/app.slice/{unit}.scope")

RUN_ENV_SCHEMA = 2

# デフォルト cgroup サンプリング間隔 (秒)。run_head.sh 実証パターン継承。
# 定期観測に加え、memory.events の変更通知でもサンプルを取る。
DEFAULT_POLL_INTERVAL_S = 0.02
# Linux poll(2) の timeout は符号付き 32 bit 整数のミリ秒。
MAX_POLL_INTERVAL_MS = (1 << 31) - 1

# timeout wrapper の TERM→KILL 猶予。v1 のハードコード `-k 10` を
# 開示・可変named const 化 (既定値は従来動作と同一)。
DEFAULT_KILL_AFTER_S = 10.0

# MEMCG_OOM_SUSPECTED の near-limit 閾値 = effective limit の 19/20 (95%)。
# memcg kill は charge が limit に達した瞬間発火し、実行中サンプリングの
# peak は POLL_INTERVAL 量子分だけ下振れする lower bound。v1 から継承した
# 95% は「上限到達からの量子遅れを吸収し、かつ limit の半端な使用率
# (5% 以上下) を除外する」幅として実測整合している (issue 121 ラウンドで
# 誤発火報告ゼロ)。v2 では判定に入力される limit が read-back 実測値
# (EFFECTIVE_LIMIT_BYTES) であり、適用されていない設定値ではない。
OOM_SUSPECT_PEAK_NUM = 19
OOM_SUSPECT_PEAK_DEN = 20

# timeout wrapper の deadline 時計は WALL_MS 起点 (t_start) より後ろ
# (fork/exec 後) に開始するため、wrapper の kill-after SIGKILL は必ず
# wall_ms >= (ext_timeout_s + kill_after_s) * 1000 で観測される。
# 事前マージンを足すと短い timeout で期限前の無関係な SIGKILL を
# EXTERNAL_TIMEOUT_KILL に誤分類するため、slack は 0 (到達必須) とする。
EXTERNAL_DEADLINE_SLACK_MS = 0

_TIMEOUT_SUFFIX_MULT = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}


def parse_timeout_duration_s(raw: str | float | int) -> float:
    """GNU timeout 互換の期間表記 (数値 + 任意接尾辞 s/m/h/d) を秒に変換。"""
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val) or val < 0:
            raise ValueError(f"invalid timeout duration: {raw!r}")
        return val
    s = raw.strip()
    if not s:
        raise ValueError("empty timeout duration")
    mult = 1.0
    if s[-1] in _TIMEOUT_SUFFIX_MULT:
        mult = _TIMEOUT_SUFFIX_MULT[s[-1]]
        s = s[:-1]
    val = float(s)
    if not math.isfinite(val) or val < 0:
        raise ValueError(f"invalid timeout duration: {raw!r}")
    return val * mult

# 終了直後の cgroup 最終読取リトライ (回数・間隔秒)。--collect の単位消滅
# との競合窓対策で、v1 の 10×10ms (終了後 sleep を WALL に計上する誤りの
# 源) を置き換える有界収集。ここにかかった時間は MEASUREMENT_OVERHEAD_MS
# に入るだけで求解時間には計上しない。実測では reap 後に一度も成功しない
# (--collect は即除去) が、kernel/ systemd の版差で読める場合があるため
# 残す (読めれば CGROUP_PEAK_STATUS=final の exact 値が得られる)。
CGROUP_FINAL_RETRIES = 3
CGROUP_FINAL_RETRY_SLEEP_S = 0.01


def _hierarchical_events() -> bool:
    """memory_localevents では子の OOM が親の memory.events に反映されない。"""
    try:
        for line in Path("/proc/self/mountinfo").read_text().splitlines():
            mount, _, fs = line.partition(" - ")
            if mount.split()[4] == "/sys/fs/cgroup" and fs.startswith("cgroup2 "):
                return "memory_localevents" not in fs.split()[2].split(",")
    except (OSError, ValueError, IndexError):
        pass
    return False


def _start_slice(name: str, limit: int) -> bool:
    """子 scope と同じ制限の親を実行ごとに新規作成する。既存単位は再利用しない。"""
    try:
        subprocess.run([
            "busctl", "--user", "call", "org.freedesktop.systemd1",
            "/org/freedesktop/systemd1", "org.freedesktop.systemd1.Manager",
            "StartTransientUnit", "ssa(sv)a(sa(sv))", name, "fail", "2",
            "MemoryMax", "t", str(limit), "MemorySwapMax", "t", "0", "0",
        ], stdout=subprocess.DEVNULL, check=True)
        return True
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"measure_solve.py: cannot start {name}: {exc}", file=sys.stderr)
        return False


def read_cgroup_peak(cgroot: Path) -> int | None:
    """cgroup の memory.peak (charge 高水位)。読めなければ None (0 埋めしない)。

    --collect は単位消滅と同時に cgroup を除去する。除去直後の読取は
    ENOENT だけでなく ENODEV (No such device) になり得るため OSError
    全体を「観測不能」にする (読み成功と読み不能は区別して開証に使う)。
    """
    try:
        return int((cgroot / "memory.peak").read_text().strip())
    except (OSError, ValueError):
        return None


def read_events(cgroot: Path) -> dict[str, int] | None:
    """memory.events の関連カウンタ (oom / oom_kill / max) を 1 回の読取で取る。

    3 カウンタは memcg 死因の独立証拠で、観測できないものは鍵ごと欠落させる
    (0 埋めで「発生なし」と取り違えない — 読み成功時の 0 は確認値、
    鍵欠落は観測不能。呼び出し側が *_seen で区別する)。
      oom_kill : kill 発生の確定証拠 → MEMCG_OOM (断定可)。
      oom      : OOM 発火 (kill まで行かず回収成功のこともあり) → 推定証拠。
      max      : charge が memory.max に衝突した回数。実測 (issue 156) では
                 実 OOM kill 直前の reclaim storm で数十回発火 — kill 直前の
                 20ms 窓を取り逃がしても peak サンプリング (95% 閾値) より
                 先に limit 到達を捉えられる。→ 推定証拠。
    """
    try:
        lines = (cgroot / "memory.events").read_text().splitlines()
    except (OSError, ValueError):
        return None
    return _parse_events(lines)


def _parse_events(lines: list[str]) -> dict[str, int] | None:
    out: dict[str, int] = {}
    for line in lines:
        parts = line.split()
        if len(parts) == 2 and parts[0] in ("oom", "oom_kill", "max"):
            try:
                out[parts[0]] = int(parts[1])
            except ValueError:
                pass
    return out if out else None


def read_memory_max(cgroot: Path) -> int | None:
    """scope に実際に適用された memory.max の read-back。

    「設定した値」ではなく cgroup から読み出した実測値を使うことで、
    scope 未適用・適用失敗・upper 未制限 ("max") と設定値を区別できる。
    数値で読めない場合 (未制限 "max" / 観測不能) は None。
    """
    try:
        v = (cgroot / "memory.max").read_text().strip()
        return int(v) if v != "max" else None
    except (OSError, ValueError):
        return None


def read_unreclaimable(cgroot: Path) -> int | None:
    """cgroup の reclaim 不能 charge (memory.stat の anon + shmem)。

    memory.peak (charge 高水位) と違い page cache を含まないため「プロセスが
    確保したメモリ」に近い。memcg OOM kill は reclaim 不能な charge (anon と
    shmem。tmpfs は shmem に計上され退避先にならない) が limit に達したとき
    発火し、reclaim 可能な cache 主体の超過は reclaim で処理されて kill に
    ならない (file cache 増加 controlled test で実測)。よって near-limit
    推定の証拠には charge peak よりこれを優先する。
    """
    total = 0
    found = False
    try:
        for line in (cgroot / "memory.stat").read_text().splitlines():
            parts = line.split()
            if parts and parts[0] in ("anon", "shmem"):
                total += int(parts[1])
                found = True
    except (OSError, ValueError):
        return None
    return total if found else None


def iec_bytes(spec: str) -> int:
    mult = {"K": 1024, "M": 1024**2, "G": 1024**3}
    spec = spec.strip().upper()
    if spec and spec[-1] in mult:
        return int(float(spec[:-1]) * mult[spec[-1]])
    return int(spec)


_SCOPE_OK: bool | None = None


def user_scope_available() -> bool:
    """`systemd-run --user --scope` がこの環境で動くか (一度だけ確認)。

    coordinator プロセスで実行する。この probe 子は rusage 高水位を残す
    (systemd-run true で実測 11.25 MiB) が、計測は fork 後の専用子で行う
    ため計測結果には一切混入しない (v1 との契約差の実質)。
    """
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


def _signal_name_for_num(sig: int) -> str:
    try:
        return signal.Signals(sig).name
    except ValueError:
        rtmin = getattr(signal, "SIGRTMIN", None)
        rtmax = getattr(signal, "SIGRTMAX", None)
        if isinstance(rtmin, int) and isinstance(rtmax, int) and rtmin <= sig <= rtmax:
            return "SIGRTMIN" if sig == rtmin else f"SIGRTMIN+{sig - rtmin}"
        return f"SIG{sig}"


def exit_signal_name(exit_code: int) -> str:
    """終了コードからシグナル名 (診断用。分類ロジックは exit_code を使う)。"""
    if exit_code < 0:
        return _signal_name_for_num(-exit_code)
    if exit_code in (137, 143):  # wrapper 等が 128+sig 表現で素通しした場合
        return _signal_name_for_num(exit_code - 128)
    return ""


def classify_exit(*, exit_code: int, oom_kill: int | None,
                  oom_attempts: int | None, limit_events: int | None,
                  events_final_observed: bool,
                  scope_applied: bool, effective_limit: int | None,
                  proximity_bytes: int | None, wrapper_present: bool,
                  ext_timeout_s: float | None, kill_after_s: float,
                  wall_ms: int | None) -> tuple[str, str]:
    """終了コード + 証拠 → (run_class, oom_evidence)。純関数 (単体テスト可)。

    proximity_bytes は near-limit 判定の証拠値: caller は reclaim 不能
    charge (anon+shmem。page cache を含まない) が観測できればそれを、
    できなければ charge 高水位 memory.peak を渡す。memcg kill は reclaim
    不能な charge が limit に達したとき発火し、reclaim 可能な cache 主体の
    超過は reclaim で kill にならない実測がある (read_unreclaimable および
    file cache controlled test 参照) ため、この順序が「cache をメモリ使用量
    と取り違えて推定 OOM にする」誤りを防げる。

    events_final_observed は memory.events を「終了後」にも読めたか
    (cgroup が reap 後も生存していたか)。counter は cgroup 寿命で単調なので、
    終了後読取の oom_kill=0 はこの実行の memcg kill を確定的に否定できる。
    親 slice からの確認には階層カウンタが有効なマウントのみを用いる。

    証拠の階層 (断定は実測証拠があるときだけ — issue 156 受入基準):
      MEMCG_OOM           oom_kill カウンタ ≥1 の実測 (scope は新規作成で
                          寿命=この実行なので、いつ観測されても当実行の事象)。
      MEMCG_OOM_SUSPECTED kill 確定カウンタ無し + deadline 未到達で、
                          scope 適用下の読取で (a) oom / max カウンタ ≥1、
                          または (b) memory.max read-back 成功 +
                          proximity ≥ 19/20·limit。
                          適用されていない制限・観測不能では絶対に発火しない。
      EXTERNAL_TIMEOUT_KILL timeout wrapper 実在で kill-after 期待時刻到達が
                          死亡時刻と時刻整合する唯一の証拠 (memcg kill なら
                          oom_kill が立つか、deadline まで生き延びない)。
      KILLED_UNKNOWN      near-limit と deadline 到達が同時成立 (真に区別
                          不能)、または SIGKILL の説明証拠が何も無い。
    適用外の limit で SUSPECTED/OOM にしないこと、証拠不足を OOM に
    寄せないこと、の両方がこの階層で保証される。

    oom / max カウンタは proximity サンプリングより先に limit 到達を捉え
    られる (実測: OOM kill 直前の reclaim storm で max が数十回発火)。
    20ms 量子の peak サンプルが kill 直後の急増を巻き戻して 95% 閾値を
    下回っても推定 OOM を維持できるため、実 OOM が KILLED_UNKNOWN に
    落ちる flake を構造的に減らす (issue 156 実測 flake への対応)。
    """
    oom_counter = oom_kill is not None and oom_kill > 0
    memcg_evidence = scope_applied and (
        (oom_attempts is not None and oom_attempts > 0)
        or (limit_events is not None and limit_events > 0))
    sigkilled = exit_code in (137, -9)
    sigtermed = exit_code in (143, -15)

    if exit_code == 0:
        # 正常 exit しても scope 内で kill が起きていれば OOM (v1 契約継承:
        # 子プロセスだけが kill された実行も OOM 事象として残す)。
        if oom_counter:
            return "MEMCG_OOM", "oom_kill-counter"
        if memcg_evidence:
            # limit に触れたが kill なしで完走。結果は有効だが「張力下で
            # 生き残った」事実は evidence で開証する (次実行の OOM 前兆)。
            return "OK", "limit-pressure-recovered"
        return "OK", "none"
    if exit_code == 124 and wrapper_present:
        # 124 は GNU timeout が deadline で TERM を送り、対象がその TERM で
        # 死んだことを表す (実測マトリクス)。wrapper 不在の exit 124 は対象コマンド
        # 自身の終了なので CRASH に留める (v1 は無条件 EXTERNAL_TIMEOUT だった)。
        return "EXTERNAL_TIMEOUT", "none"
    if sigtermed:
        # wrapper 下でも wrapper 自身の TERM は 124 として現れるため、
        # 143/-15 は harness 外部由来の TERM。原因は不明 (断定しない)。
        return "KILLED_SIGTERM", "none"
    if not sigkilled:
        return "CRASH", "none"

    near = (scope_applied and effective_limit is not None and effective_limit > 0
            and proximity_bytes is not None
            and proximity_bytes * OOM_SUSPECT_PEAK_DEN
            >= effective_limit * OOM_SUSPECT_PEAK_NUM)
    deadline_ms: float | None = None
    if wrapper_present and ext_timeout_s is not None:
        deadline_ms = (ext_timeout_s + kill_after_s) * 1000.0
    at_deadline = (deadline_ms is not None and wall_ms is not None
                   and wall_ms + EXTERNAL_DEADLINE_SLACK_MS >= deadline_ms)

    if oom_counter:
        return "MEMCG_OOM", "oom_kill-counter"
    if events_final_observed:
        # 終了後にもカウンタ読取に成功しており oom_kill=0 — カウンタは
        # cgroup 寿命で単調なので、この実行での memcg kill は発生していない
        # と確認できる。SIGKILL は外部起源で、時刻整合する唯一の積極証拠は
        # deadline 到達 (成立時) か、さもなくば起源不明 (断定しない)。
        if at_deadline:
            return "EXTERNAL_TIMEOUT_KILL", "final-events-no-kill"
        return "KILLED_UNKNOWN", "final-events-no-kill"
    if near and at_deadline:
        # limit 到達 kill と timeout kill-after が同時成立し得る時刻。
        # 終了後の最終観測が取れていない以上、カウンタがあっても実行中
        # 値でしかなく区別不能 (断定しない)。
        return "KILLED_UNKNOWN", "ambiguous-counter-missing"
    if at_deadline:
        # deadline 到達は死亡時刻と時刻整合する唯一の証拠。対象は deadline
        # まで生き延びており、その前の memcg カウンタ (oom/max) は死亡時点
        # ではなく過去の張力を記述する (kill なら oom_kill が立っていた)。
        # 「cache 突発で max 発火 + 通常 timeout kill」の実行を誤って推定
        # OOM にしないための順序。カウンタ値はフィールドで開証済み。
        return "EXTERNAL_TIMEOUT_KILL", "none"
    if memcg_evidence:
        return "MEMCG_OOM_SUSPECTED", "memcg-events-without-kill-counter"
    if near:
        return "MEMCG_OOM_SUSPECTED", "near-limit-without-counter"
    return "KILLED_UNKNOWN", "none"


def _sample_cgroup(cgroot: Path, st: dict, poll_ms: int) -> None:
    # --collect は次の定期観測より先に scope を消し得る。kernfs の変更通知は
    # 同じ fd を読み直すと解除されるので、監視を張ったままカウンタを取得する。
    while not st["stop"].is_set():
        try:
            with (cgroot / "memory.events").open() as events:
                watcher = select.poll()
                watcher.register(events, select.POLLPRI)
                while not st["stop"].is_set():
                    events.seek(0)
                    _sample_cgroup_once(cgroot, st, _parse_events(events.readlines()))
                    watcher.poll(poll_ms)
        except OSError:
            # scope 作成前・除去後・権限不足でも他の計器は独立に観測する。
            _sample_cgroup_once(cgroot, st, None)
            st["stop"].wait(poll_ms / 1000)


def _sample_cgroup_once(cgroot: Path, st: dict, ev: dict[str, int] | None) -> None:
    """cgroup 計器 (charge peak / reclaim 不能 charge / memory.events /
    memory.max) を 1 回読む。

    読み成功は st の *_seen フラグに記録する — 「0 と読めた」と
    「読めない」は別事実であり、OOM_KILL=0 (kill 無しの確認) と
    OOM_KILL=空 (観測不能) を区別する開証の根拠になる。
    """
    p = read_cgroup_peak(cgroot)
    if p is not None:
        st["peak_seen"] = True
        st["peak"] = max(st["peak"], p)
    a = read_unreclaimable(cgroot)
    if a is not None:
        st["unrec"] = max(st["unrec"], a)
    if ev is not None:
        st["events_seen"] = True
        st["oom"] = max(st["oom"], ev.get("oom", 0))
        st["oomkill"] = max(st["oomkill"], ev.get("oom_kill", 0))
        st["maxevt"] = max(st["maxevt"], ev.get("max", 0))
    m = read_memory_max(cgroot)
    if m is not None:
        st["limit_seen"] = True
        st["limit"] = m


def _measure_worker(full_cmd: list[str], cgroot: Path, scope_applied: bool,
                    out_fd: int, err_fd: int, poll_ms: int, report_w: int,
                    class_ctx: dict, slice_root: Path | None) -> None:
    """fork された測量子プロセス本体: spawn→reap を計り報告を pipe に書く。

    rusage 意味論 (本実測で確定した Linux の事実を契約化する):
      * fork 直後の子では RUSAGE_CHILDREN が 0 から始まり、このプロセスが
        wait したツリーだけを蓄積する (実測: probe/heavy 子は混入しない)。
      * ただし ru_maxrss は fork 時の親 (この測量子) の高水位を exec 経由で
        伝播するため、PROCESS_MAXRSS_BYTES は「対象ツリーの RSS 高水位 ∪
        測量子自身の footprint (~9-12 MiB 実測)」の上界になる。対象が
        footprint より大きい実 solve では対象の高水位そのもの。runner
        由来の下駄は上記 footprint に有界化され (v1 は probe や過去 child
        が無制限に混入した)、cgroup 側の計器 (runner は scope 外) と
        memory.stat anon には一切現れない。
      * 孫ツリー (systemd-run exec 対象 → timeout → solver) の高水位は
        wait 連鎖で蓄積される (実測: 孫経由 500 MiB が捕捉できる)。
    """
    st = {"peak": 0, "peak_seen": False, "unrec": 0,
          "oom": 0, "oomkill": 0, "maxevt": 0, "events_seen": False,
          "limit": None, "limit_seen": False, "stop": threading.Event()}

    thr: threading.Thread | None = None
    if scope_applied:
        thr = threading.Thread(target=_sample_cgroup, args=(cgroot, st, poll_ms),
                               daemon=True)
        thr.start()

    t_start = time.perf_counter()
    proc = subprocess.Popen(full_cmd, stdout=out_fd, stderr=err_fd)
    exit_code = proc.wait()  # blocking waitpid: 終了検出はイベント駆動
    t_reap = time.perf_counter()

    st["stop"].set()
    if thr is not None:
        thr.join()

    # テスト seam: 終了後収集に既知の遅延を注入し、WALL_MS に混入しないことを
    # マシン起動速度に依存せず決定的に検証する (運用経路では未設定)。
    post_delay_ms = int(os.environ.get("OTSPOT_MS156_TEST_POST_EXIT_DELAY_MS", "0"))
    if post_delay_ms > 0:
        time.sleep(post_delay_ms / 1000.0)

    # 終了直後の有界リトライ (収集)。wall 計測は既に t_reap で確定しており、
    # ここ以降は MEASUREMENT_OVERHEAD_MS として分離開示される。
    # 計器ごとに独立して読む — memory.peak が読めなくても memory.events が
    # 読める (逆も) ため、全計器が揃うかリトライ回数を使い切るまで続ける。
    peak_final = limit_final = None
    events_final: dict[str, int] | None = None
    if slice_root is not None:
        peak_final = read_cgroup_peak(slice_root)
        limit_final = read_memory_max(slice_root)
        if _hierarchical_events():
            events_final = read_events(slice_root)
    for _ in range(CGROUP_FINAL_RETRIES if scope_applied else 0):
        if peak_final is None:
            peak_final = read_cgroup_peak(cgroot)
        if events_final is None:
            events_final = read_events(cgroot)
        if limit_final is None:
            limit_final = read_memory_max(cgroot)
        if (peak_final is not None and events_final is not None
                and (limit_final is not None or st["limit_seen"])):
            break
        time.sleep(CGROUP_FINAL_RETRY_SLEEP_S)

    st["peak_seen"] = st["peak_seen"] or peak_final is not None
    st["limit_seen"] = st["limit_seen"] or limit_final is not None
    if events_final is not None:
        st["events_seen"] = True
        st["oom"] = max(st["oom"], events_final.get("oom", 0))
        st["oomkill"] = max(st["oomkill"], events_final.get("oom_kill", 0))
        st["maxevt"] = max(st["maxevt"], events_final.get("max", 0))
    if limit_final is not None:
        st["limit"] = limit_final

    if peak_final is not None:
        # final が読めた = memory.peak そのものの exact 高水位 (sampled
        # lower bound より大きいことはないはずだが max で安全にとる)。
        cgroup_peak: int | None = max(st["peak"], peak_final)
        peak_status = "final"
    elif st["peak_seen"]:
        cgroup_peak = st["peak"]
        peak_status = "sampled"
    else:
        cgroup_peak = None
        peak_status = "unobserved"

    process_maxrss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    process_maxrss = process_maxrss * 1024 if process_maxrss > 0 else None

    # near-limit 判定の証拠値は reclaim 不能 charge 優先 (reclaim 可能な
    # page cache を OOM 証拠にしない)。
    proximity = st["unrec"] if st["unrec"] > 0 else cgroup_peak
    wall_ms = int(round((t_reap - t_start) * 1000))
    run_class, oom_evidence = classify_exit(
        exit_code=exit_code,
        oom_kill=st["oomkill"] if st["events_seen"] else None,
        oom_attempts=st["oom"] if st["events_seen"] else None,
        limit_events=st["maxevt"] if st["events_seen"] else None,
        events_final_observed=events_final is not None and "oom_kill" in events_final,
        scope_applied=scope_applied,
        effective_limit=st["limit"] if st["limit_seen"] else None,
        proximity_bytes=proximity,
        wrapper_present=class_ctx["wrapper_present"],
        ext_timeout_s=class_ctx["ext_timeout_s"],
        kill_after_s=class_ctx["kill_after_s"], wall_ms=wall_ms)

    if not scope_applied:
        oom_kill_status = "scope-not-applied"
    elif st["events_seen"]:
        oom_kill_status = "observed"
    else:
        oom_kill_status = "not-observed"

    t_report = time.perf_counter()
    report = {
        "EXIT": exit_code,
        "EXIT_SIGNAL": exit_signal_name(exit_code),
        "RUN_CLASS": run_class,
        "OOM_EVIDENCE": oom_evidence,
        "WALL_MS": wall_ms,
        "MEASUREMENT_OVERHEAD_MS": int(round((t_report - t_reap) * 1000)),
        "POLL_INTERVAL_MS": poll_ms,
        "SCOPE_APPLIED": 1 if scope_applied else 0,
        "EFFECTIVE_LIMIT_BYTES": st["limit"] if st["limit_seen"] else None,
        "CGROUP_PEAK_BYTES": cgroup_peak,
        "CGROUP_PEAK_STATUS": peak_status,
        # reclaim 不能 charge (anon+shmem) 高水位のサンプリング値で、
        # page cache を除く (POLL_INTERVAL 量子の lower bound)。scope 時にのみ観測。
        "CGROUP_UNRECLAIMABLE_SAMPLED_BYTES": st["unrec"] if st["unrec"] > 0 else None,
        "PROCESS_MAXRSS_BYTES": process_maxrss,
        # memory.events 3 カウンタ (scope 寿命 = この実行)。OOM_KILL_STATUS は
        # 3 つ共通の観測状態 (同一読取): observed / not-observed /
        # scope-not-applied。値 が 0 は「読めて発生なし」の確認、空は観測不能。
        "OOM_KILL": st["oomkill"] if st["events_seen"] else None,
        "OOM_ATTEMPTS": st["oom"] if st["events_seen"] else None,
        "LIMIT_EVENTS": st["maxevt"] if st["events_seen"] else None,
        "OOM_KILL_STATUS": oom_kill_status,
    }
    os.write(report_w, json.dumps(report).encode())


def _coordinator_failure(run_dir: Path, cmd: list[str], reason: str) -> int:
    """内部失敗でも run.env を残す (MISSING_RUN と区別し、原因を開示)。"""
    lines = [
        "RUN_ENV_SCHEMA=2", "CMD=" + " ".join(map(str, cmd)),
        "EXIT=", "EXIT_SIGNAL=", "RUN_CLASS=INTERNAL_ERROR",
        "OOM_EVIDENCE=runner-error", "WALL_MS=", "MEASUREMENT_OVERHEAD_MS=",
        "HARNESS_TOTAL_MS=", "POLL_INTERVAL_MS=", "SCOPE_APPLIED=",
        "CONFIGURED_LIMIT_BYTES=", "EFFECTIVE_LIMIT_BYTES=",
        "CGROUP_PEAK_BYTES=", "CGROUP_PEAK_STATUS=",
        "CGROUP_UNRECLAIMABLE_SAMPLED_BYTES=", "PROCESS_MAXRSS_BYTES=",
        "PEAK_BYTES=", "PEAK_SOURCE=", "OOM_KILL=", "OOM_ATTEMPTS=",
        "LIMIT_EVENTS=", "OOM_KILL_STATUS=",
        f"RUNNER_ERROR={reason}",
    ]
    (run_dir / "run.env").write_text("\n".join(lines) + "\n")
    print(f"measure_solve.py: {reason}", file=sys.stderr)
    return 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--unit-name", required=True)
    ap.add_argument("--mem-max", default="12G")
    ap.add_argument("--ext-timeout", default=None)
    ap.add_argument("--kill-after", default=f"{DEFAULT_KILL_AFTER_S:g}",
                    help="timeout wrapper の TERM→KILL 猶予 (GNU timeout 期間表記可)")
    ap.add_argument("--poll-interval", type=float,
                    default=DEFAULT_POLL_INTERVAL_S)
    ap.add_argument("--no-scope", action="store_true",
                    help="user scope を使わず直接実行 (memcg 保護・cgroup "
                         "計器なし。rusage 側のメモリ計測と終了分類は継続。"
                         "分類は scope 証拠を要求するので MEMCG_OOM 系は "
                         "発火しない)")
    # テスト seam (運用経路では使わない): cgroup 読取先パスだけ別物に差し替え、
    # 「scope を適用したが memory.peak / memory.events が観測できない」状態を
    # 決定的に作る。既定の --help には出さない。
    ap.add_argument("--_cgroot", default=None, help="internal test seam")
    args, cmd = ap.parse_known_args()
    interval_ms = args.poll_interval * 1000
    if not 0 < interval_ms <= MAX_POLL_INTERVAL_MS:
        ap.error(f"--poll-interval must be in (0, {MAX_POLL_INTERVAL_MS / 1000}] seconds")
    poll_ms = math.ceil(interval_ms)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("measure_solve.py: no command after --", file=sys.stderr)
        return 2

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    uid = os.getuid()
    # PID を接尾して unit 名衝突 (同名 transient scope の残存/fragment で
    # "already loaded" 失敗する race) を構造的に排除する (v1 契約継承)。
    unit = f"{args.unit_name}-{os.getpid()}"
    cgroot = Path(CGROOT_TMPL.format(uid=uid, unit=unit))
    if args._cgroot:  # テスト seam: 読取先だけ無効パスに差し替える
        cgroot = Path(args._cgroot)

    scope_applied = (not args.no_scope) and user_scope_available()
    # --no-scope は明示降格 (probe 自体走らせない)。user manager 不在環境
    # (CI runner 等) も自動降格: rusage 側メモリ計測と終了分類は有効のまま、
    # memcg 由来の分類は scope 証拠を要求するので発火しない。

    # テスト seam: coordinator で意図的に重い子プロセスを reap し、rusage
    # 混入耐性 (fork 隔離) を決定的に検証できるようにする。運用経路では
    # 環境変数を設定しない。v1 実装ならこの重さが PEAK に混入する。
    heavy_mb = int(os.environ.get("OTSPOT_MS156_TEST_HEAVY_PROBE_MB", "0"))
    if heavy_mb > 0:
        subprocess.run([sys.executable, "-c",
                        f"x = bytearray({heavy_mb} * 1024 * 1024)"])

    full: list[str] = []
    if scope_applied:
        full = ["systemd-run", "--user", "--scope", "--collect",
                "--unit", unit,
                "-p", f"MemoryMax={args.mem_max}",
                # MemorySwapMax=0: swap を有効にすると MemoryMax 超過が swap
                # 退避に逃げて OOM 分類が緩む (issue 121 実測: 1G cap 下で
                # footprint 1.5G が生存 exit 0)。超過を即座の cgroup kill にする。
                "-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue"]
    ext_timeout_s = (
        parse_timeout_duration_s(args.ext_timeout)
        if args.ext_timeout is not None and str(args.ext_timeout).strip() != ""
        else None
    )
    kill_after_s = parse_timeout_duration_s(args.kill_after)
    wrapper_present = ext_timeout_s is not None
    if wrapper_present:
        full += ["timeout", "-k", str(args.kill_after), str(args.ext_timeout)]
    full += cmd

    class_ctx = {"wrapper_present": wrapper_present,
                 "ext_timeout_s": ext_timeout_s,
                 "kill_after_s": kill_after_s}

    stdout_f = (run_dir / "stdout.log").open("wb")
    stderr_f = (run_dir / "stderr.log").open("wb")

    report_r, report_w = os.pipe()
    t_coordinator = time.perf_counter()
    slice_root = None
    previous_term = None
    try:
        if scope_applied and not args._cgroot:
            name = f"app-otspot{uuid.uuid4().hex}.slice"
            if _start_slice(name, iec_bytes(args.mem_max)):
                slice_root = cgroot.parent / name
                cgroot = slice_root / cgroot.name
                full.insert(1, f"--slice={name}")

        pid = os.fork()
        if pid == 0:
            # 測量子プロセス。この fork 時点以降、coordinator の一切
            # (probe・seam 子を含む RUSAGE_CHILDREN) は計測に入らない。
            os.close(report_r)
            try:
                _measure_worker(full, cgroot, scope_applied,
                                stdout_f.fileno(), stderr_f.fileno(),
                                poll_ms, report_w, class_ctx, slice_root)
            except BaseException as exc:  # noqa: BLE001 - 子クラッシュは開示して散る
                try:
                    os.write(report_w, json.dumps(
                        {"RUNNER_CHILD_ERROR": repr(exc)}).encode())
                except OSError:
                    pass
            os.close(report_w)
            os._exit(0)

        os.close(report_w)
        try:
            # 親だけが TERM を割り込みとして扱い、専用 slice を確実に停止する。
            if slice_root is not None:
                previous_term = signal.signal(signal.SIGTERM, signal.default_int_handler)
            chunks = []
            while True:
                b = os.read(report_r, 65536)
                if not b:
                    break
                chunks.append(b)
            os.waitpid(pid, 0)
        except BaseException:
            # 割り込み等で測量子との接続が切れた: 子を殺して開示退出。
            try:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
            except OSError:
                pass
            stdout_f.close()
            stderr_f.close()
            os.close(report_r)
            return _coordinator_failure(run_dir, cmd, "runner interrupted")
        os.close(report_r)
    finally:
        if slice_root is not None:
            try:
                subprocess.run(["systemctl", "--user", "stop", slice_root.name], check=True)
            except (OSError, subprocess.CalledProcessError) as exc:
                print(f"measure_solve.py: cannot stop {slice_root.name}: {exc}", file=sys.stderr)
            finally:
                if previous_term is not None:
                    signal.signal(signal.SIGTERM, previous_term)
    harness_total_ms = int(round((time.perf_counter() - t_coordinator) * 1000))
    stdout_f.close()
    stderr_f.close()

    try:
        report = json.loads(b"".join(chunks).decode())
    except (ValueError, UnicodeDecodeError) as exc:
        return _coordinator_failure(run_dir, cmd, f"bad report: {exc!r}")
    if "RUNNER_CHILD_ERROR" in report:
        return _coordinator_failure(run_dir, cmd,
                                    f"worker error: {report['RUNNER_CHILD_ERROR']}")
    if "EXIT" not in report:
        return _coordinator_failure(run_dir, cmd, "worker reported nothing")

    def v(key: str) -> str:
        val = report.get(key)
        return "" if val is None else str(val)

    configured = iec_bytes(args.mem_max)
    env = [
        f"RUN_ENV_SCHEMA={RUN_ENV_SCHEMA}",
        "CMD=" + " ".join(map(str, cmd)),
        f"EXIT={v('EXIT')}",
        f"EXIT_SIGNAL={v('EXIT_SIGNAL')}",
        f"RUN_CLASS={v('RUN_CLASS')}",
        f"OOM_EVIDENCE={v('OOM_EVIDENCE')}",
        f"WALL_MS={v('WALL_MS')}",
        f"MEASUREMENT_OVERHEAD_MS={v('MEASUREMENT_OVERHEAD_MS')}",
        f"HARNESS_TOTAL_MS={harness_total_ms}",
        f"POLL_INTERVAL_MS={v('POLL_INTERVAL_MS')}",
        f"SCOPE_APPLIED={v('SCOPE_APPLIED')}",
        f"CONFIGURED_LIMIT_BYTES={configured}",
        f"EFFECTIVE_LIMIT_BYTES={v('EFFECTIVE_LIMIT_BYTES')}",
        f"CGROUP_PEAK_BYTES={v('CGROUP_PEAK_BYTES')}",
        f"CGROUP_PEAK_STATUS={v('CGROUP_PEAK_STATUS')}",
        f"CGROUP_UNRECLAIMABLE_SAMPLED_BYTES={v('CGROUP_UNRECLAIMABLE_SAMPLED_BYTES')}",
        f"PROCESS_MAXRSS_BYTES={v('PROCESS_MAXRSS_BYTES')}",
        # 互換フィールド (v1 消費者向け): v2 では PEAK_BYTES は
        # PROCESS_MAXRSS_BYTES の同値コピー。異なる指標の max は二度と
        # 書かない (PEAK_SOURCE は単一指標であることを示す定数)。
        f"PEAK_BYTES={v('PROCESS_MAXRSS_BYTES')}",
        "PEAK_SOURCE=process-maxrss",
        f"OOM_KILL={v('OOM_KILL')}",
        f"OOM_ATTEMPTS={v('OOM_ATTEMPTS')}",
        f"LIMIT_EVENTS={v('LIMIT_EVENTS')}",
        f"OOM_KILL_STATUS={v('OOM_KILL_STATUS')}",
        f"MEM_MAX={args.mem_max}",
        f"MEM_MAX_BYTES={configured}",
        f"EXT_TIMEOUT={args.ext_timeout or ''}",
        f"KILL_AFTER={kill_after_s:g}",
    ]
    (run_dir / "run.env").write_text("\n".join(env) + "\n")
    return report["EXIT"] if isinstance(report["EXIT"], int) else 2


if __name__ == "__main__":
    sys.exit(main())
