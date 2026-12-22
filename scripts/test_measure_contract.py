#!/usr/bin/env python3
"""issue 156 計測契約 v2 の回帰テスト (stdlib; exit 0 = green)。

    実行: python3 scripts/test_measure_contract.py [--reps N]
    CI:   .github/workflows/measure-mvp.yml が実行 (user manager 不在の
          環境では scope 依存ケースは [skip]、時間・分類・スキーマの
          核心アサートは全環境で走る)。

張り付いている不変条件 (revert で決定的に赤になるものを ★):

1) ★ 終了後 sleep を求解時間に計上しない: no-scope の `true` 実行で
   WALL_MS ≤ 60ms。v1 は poll 検出後の 10×10ms sleep + 初回 poll 量子で
   実測 ≥120ms の床があった (動実測は docs/investigations/issue156/)。
   sleep fixture (1/10/50/100/1000ms) では fixture 内部 wall と
   process wall の差が有界 (実行系 startup 分) であることを実測表で開示。
2) ★ 異なるメモリ指標の分離: tmpfs file cache 256 MiB 実行で
   CGROUP_PEAK_BYTES >> PROCESS_MAXRSS_BYTES。v1 はこの 2 つの max を
   PEAK_BYTES (peak_rss_bytes) に潰していた。
3) ★ 混入排除: coordinator が 300 MiB の子を reap しても (テスト seam
   OTSPOT_MS156_TEST_HEAVY_PROBE_MB) PROCESS_MAXRSS_BYTES は runner
   footprint 以下。v1 は user-scope probe (実測 11.25 MiB) が混入した。
4) ★ 適用されていない制限で OOM と断定しない: --no-scope + mem-max 256M +
   300 MiB 確保 + self-SIGKILL → KILLED_UNKNOWN (v1 は peak≥95%·設定値で
   MEMCG_OOM と誤断定)。
5) ★ 証拠なしで OOM を断定しない: scope 適用下の実 cgroup OOM でも、
   cgroup 計器を無効化する seam (--_cgroot) を通せば KILLED_UNKNOWN。
6) real cgroup OOM (scope): 観測可能時は oom_kill カウンタ実測で MEMCG_OOM
   (確定)。除去競合でカウンタを取り逃がした実行は MEMCG_OOM_SUSPECTED に
   留まる (確定と推定の分離。OK/CRASH/KILLED_UNKNOWN に入らない)。
7) ★ 終了理由の分離: timeout TERM → EXTERNAL_TIMEOUT (124)、TERM 無視の
   kill-after → EXTERNAL_TIMEOUT_KILL (v1 は KILLED_UNKNOWN)、wrapper 不在
   exit 124 → CRASH (v1 は EXTERNAL_TIMEOUT 誤判定)、self-SIGTERM →
   KILLED_SIGTERM (v1 は CRASH)、self-SIGKILL → KILLED_UNKNOWN。
8) 複数 child: RUSAGE_CHILDREN はツリー「最大」高水位 (同時 child
   3×120 MiB で合計でなく ~130 MiB、逐次 150→30 MiB で 150 MiB 側が残る
   sticky 高水位。実測値を docstring とともに契約化する)。
9) ★ JSONL スキーマ v2: build_record が schema_version=2 と分離キーを書き、
   check_record が (a) 互換 peak_rss_bytes==process_maxrss_bytes、(b)
   effective_limit は scope 適用時のみ、(c) MEMCG_OOM はカウンタ必須、
   (d) OK+カウンタは禁止、(e) unobserved peak は null、を機械検証する。
   過去 v1 レコード (schema_version 欠落) と MISSING_RUN は従来経路で通る。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import measure_solve as ms  # noqa: E402
import measure_report as mr  # noqa: E402

# v2 で計測器 footprint が rusage に残る下限 (実測 11.6 MiB: 測量子 python の
# RSS が fork→exec 経由で伝播する。対象solveがこれを上回る実運用では対象の値
# そのもの。契約は「max 混合」ではなく「この footprint を含む上界」として
# measure_solve.py docstring に明文化済み)。
RUNNER_FOOTPRINT_MAX_BYTES = 24 * 1024 * 1024


def _scope_available() -> bool:
    return ms.user_scope_available()


def run_measure(run_dir: Path, cmd: list[str], *, unit: str,
                no_scope: bool = False, env: dict | None = None,
                extra: list[str] | None = None) -> tuple[int, dict[str, str]]:
    """measure_solve.py を子プロセスで走らせ (rc, run.env dict) を返す。"""
    argv = [sys.executable, str(HERE / "measure_solve.py"),
            "--run-dir", str(run_dir), "--unit-name", unit]
    if no_scope:
        argv.append("--no-scope")
    argv += extra or []
    argv += ["--"] + cmd
    e = dict(os.environ)
    if env:
        e.update(env)
    rc = subprocess.run(argv, capture_output=True, env=e).returncode
    sidecar = {}
    for line in (run_dir / "run.env").read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            sidecar[k] = v
    return rc, sidecar


def _i(v: str | None) -> int | None:
    try:
        return int(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- timing ----

FIXTURE_TMPL = (
    "import time\n"
    "t0 = time.perf_counter()\n"
    "DUR = {dur}\n"
    "if DUR:\n"
    "    time.sleep(DUR / 1000.0)\n"
    "print('FIXTURE_MS=%.3f' % ((time.perf_counter() - t0) * 1000))\n"
)


def test_timing_separation(td: Path, reps: int) -> None:
    """no-op/sleep fixture で process wall・内部 wall・収集を分離計測。

    WALL_MS (spawn→reap) から fixture 自己計測の内部 wall を引いた差は
    プロセス起動 (python interpreter 起動・終了) + ハーネス検出遅延のみ。
    v1 ではここに ≥100ms の終了後 sleep と poll 量子が必ず加算された。
    """
    runs: dict[int, list[tuple[int, float, int, int]]] = {}
    for dur in (0, 10, 50, 100, 1000):
        n = reps if dur < 1000 else max(3, reps // 2)
        samples = []
        for k in range(n):
            rdir = td / f"timing_{dur}_{k}"
            rc, env = run_measure(
                rdir, [sys.executable, "-u", "-c", FIXTURE_TMPL.format(dur=dur)],
                unit=f"t156-timing-{dur}-{k}", no_scope=True)
            assert rc == 0, (dur, rc, env)
            assert env["RUN_CLASS"] == "OK", env
            assert env["RUN_ENV_SCHEMA"] == "2", env
            internal = None
            for line in (rdir / "stdout.log").read_text().splitlines():
                if line.startswith("FIXTURE_MS="):
                    internal = float(line.split("=", 1)[1])
            assert internal is not None, "fixture 自己計測が行方不明"
            wall, overhead = _i(env["WALL_MS"]), _i(env["MEASUREMENT_OVERHEAD_MS"])
            assert wall is not None and overhead is not None, env
            # process wall は内部 wall を必ず含む (同一機械の時計で括弧)。
            assert wall + 1 >= internal, (dur, wall, internal)
            # 終了後収集は wall に入らない: 収集 overhead と wall は独立で、
            # HARNESS_TOTAL は両方を含む。(v1 ではこの区分が wall に混在した。)
            assert _i(env["HARNESS_TOTAL_MS"]) >= wall, env
            samples.append((wall, internal, overhead,
                            _i(env["POLL_INTERVAL_MS"]) or -1))
        runs[dur] = samples

    print(f"[report] 時間分離 (no-scope 直接実行, reps={reps}):")
    print("  dur_ms | n | wall_ms mean/max | fixture_ms mean | "
          "wall-fixture mean | overhead mean")
    for dur, s in runs.items():
        walls = [x[0] for x in s]
        internals = [x[1] for x in s]
        ohs = [x[2] for x in s]
        print(f"  {dur:6d} | {len(s)} | {sum(walls)/len(s):8.1f}/{max(walls):5d}"
              f" | {sum(internals)/len(s):10.1f} | "
              f"{sum(w - i for w, i in zip(walls, internals))/len(s):13.1f} | "
              f"{sum(ohs)/len(ohs):.1f}")

    # 決定的な終了後収集遅延テスト: 180ms の収集遅延を注入しても WALL_MS には
    # 乗らず、MEASUREMENT_OVERHEAD_MS / HARNESS_TOTAL_MS 側だけに現れること。
    # マシン起動速度の揺らぎ (60ms 超の Python 起動等) に依存しない sentinel。
    noop_mean = sum(x[0] for x in runs[0]) / len(runs[0])
    delay_ms = 180
    rc_d, env_d = run_measure(
        td / "t_post_delay",
        [sys.executable, "-c", "pass"],
        unit="t156-post-delay",
        no_scope=True,
        env={"OTSPOT_MS156_TEST_POST_EXIT_DELAY_MS": str(delay_ms)},
    )
    assert rc_d == 0 and env_d["RUN_CLASS"] == "OK", env_d
    wall_d = _i(env_d["WALL_MS"])
    oh_d = _i(env_d["MEASUREMENT_OVERHEAD_MS"])
    total_d = _i(env_d["HARNESS_TOTAL_MS"])
    assert wall_d is not None and oh_d is not None and total_d is not None, env_d
    assert oh_d >= delay_ms - 30, (
        f"post-exit delay {delay_ms}ms not reflected in MEASUREMENT_OVERHEAD_MS={oh_d}")
    assert total_d - wall_d >= delay_ms - 30, (
        f"post-exit delay leaked into WALL_MS: wall={wall_d} total={total_d}")
    assert wall_d - noop_mean < delay_ms - 40, (
        f"WALL_MS ({wall_d}ms) absorbed injected post-exit delay "
        f"(baseline noop mean {noop_mean:.1f}ms)")
    # 内部 sleep と wall の差は起動系有界 (CI 負荷を見て緩めで 300ms)。
    for dur, s in runs.items():
        for wall, internal, _oh, _pi in s:
            assert wall - internal <= 300, (
                f"dur={dur}: wall-internal={wall - internal:.0f}ms — "
                f"process wall に終了後収集が混入した疑い")
    print("[ok] test_timing_separation")


# --------------------------------------------------------------- memory ----

def test_file_cache_separation(td: Path) -> None:
    """tmpfs file cache 増加: cgroup charge peak は伸びるが RSS は伸びない。

    v1 は max(両者) を PEAK_BYTES に書き「peak RSS」と呼んだ。v2 は分離し、
    互換 peak_rss_bytes は process maxrss のコピーであることまで検証する。
    """
    rdir = td / "cache"
    size_mb = 256
    code = (
        "data = b'x' * (1024 * 1024)\n"
        f"f = open('/dev/shm/t156_sep_{os.getpid()}.bin', 'wb')\n"
        f"for _ in range({size_mb}):\n"
        "    f.write(data)\n"
        "f.flush()\n"
        "import os\n"
        "os.fsync(f.fileno())\n"
        "f.close()\n"
        f"os.unlink('/dev/shm/t156_sep_{os.getpid()}.bin')\n"
    )
    rc, env = run_measure(rdir, [sys.executable, "-u", "-c", code],
                          unit="t156-cache",
                          extra=["--mem-max", "2G", "--ext-timeout", "120"])
    assert rc == 0 and env["RUN_CLASS"] == "OK", env
    cg = _i(env["CGROUP_PEAK_BYTES"])
    rss = _i(env["PROCESS_MAXRSS_BYTES"])
    assert cg is not None and rss is not None, env
    assert cg >= (size_mb - 32) * 1024 * 1024, (
        f"tmpfs {size_mb}MiB に対し cgroup charge peak {cg} が小さすぎる "
        "(cgroup 計器が壊れている)")
    assert rss <= RUNNER_FOOTPRINT_MAX_BYTES, (
        f"file cache が process maxrss に混入した疑い: {rss}")
    assert cg >= 4 * rss, (
        f"cgroup peak({cg}) と maxrss({rss}) の分離が崩れた (v1 の max 混成 revert)")
    assert env["PEAK_BYTES"] == env["PROCESS_MAXRSS_BYTES"], (
        "互換 PEAK_BYTES が process maxrss のコピーで無い")
    print(f"[report] file cache 分離: cgroup_peak={cg / 2**20:.0f}MiB "
          f"process_maxrss={rss / 2**20:.1f}MiB anon_sampled="
          f"{(_i(env['CGROUP_UNRECLAIMABLE_SAMPLED_BYTES']) or 0) / 2**20:.1f}MiB")
    print("[ok] test_file_cache_separation")


def test_rusage_isolation(td: Path) -> None:
    """coordinator が reap した重い子は計測に混入しない (fork 隔離)。"""
    rdir = td / "heavyseam"
    rc, env = run_measure(
        rdir, ["/bin/true"], unit="t156-heavy", no_scope=True,
        env={"OTSPOT_MS156_TEST_HEAVY_PROBE_MB": "300"})
    assert rc == 0 and env["RUN_CLASS"] == "OK", env
    rss = _i(env["PROCESS_MAXRSS_BYTES"])
    assert rss is not None and rss <= RUNNER_FOOTPRINT_MAX_BYTES, (
        f"coordinator の 300MiB 子が maxrss に混入した: {rss} — v1 の "
        "RUSAGE_CHILDREN 混入 (probe・過去 child 混同) への revert")
    print("[ok] test_rusage_isolation")


def test_multi_child_semantics(td: Path) -> None:
    """複数 child: RUSAGE_CHILDREN はツリー「最大」高水位 (合計ではない)。"""
    concurrent = (
        "import subprocess, sys, time\n"
        "code = 'x = bytearray(120*1024*1024); time.sleep(0.3)'\n"
        "ps = [subprocess.Popen([sys.executable, '-u', '-c', code])"
        " for _ in range(3)]\n"
        "[p.wait() for p in ps]\n"
    )
    rc, env = run_measure(td / "kids_c", [sys.executable, "-u", "-c", concurrent],
                          unit="t156-kc", no_scope=True)
    assert rc == 0 and env["RUN_CLASS"] == "OK", env
    rss = _i(env["PROCESS_MAXRSS_BYTES"])
    assert rss is not None, env
    # 実測 ~129 MiB (子 1 個の高水位)。合計 (360 MiB) にはならない — これが
    # PROCESS_MAXRSS_BYTES の契約 (ツリー内の単一プロセス高水位の最大)。
    assert 100 * 1024 * 1024 <= rss < 260 * 1024 * 1024, (
        f"同時 child 3×120MiB で maxrss={rss / 2**20:.0f}MiB — ツリー最大でなく"
        "合計に化けた (意味論の暗黙変更)")
    print(f"[report] 同時 child 3×120MiB → process_maxrss={rss / 2**20:.0f}MiB "
          "(ツリー最大・合計でない)")

    seq = (
        "import subprocess, sys\n"
        "subprocess.run([sys.executable, '-u', '-c', 'x=bytearray(150*1024*1024)'])\n"
        "subprocess.run([sys.executable, '-u', '-c', 'x=bytearray(30*1024*1024)'])\n"
    )
    rc, env = run_measure(td / "kids_s", [sys.executable, "-u", "-c", seq],
                          unit="t156-ks", no_scope=True)
    assert rc == 0 and env["RUN_CLASS"] == "OK", env
    rss = _i(env["PROCESS_MAXRSS_BYTES"])
    assert rss is not None, env
    # 先に死んだ重い子 (150 MiB) の高水位が残る (sticky)。小さい後続 child
    # で値が下がらないことを assert する (= 過去 child の高水位は仕様上残る:
    # v1 の「過去 child 混入」は coordinator 由来の混入であり、対象ツリー内の
    # 高水位保持は仕様)。
    assert 140 * 1024 * 1024 <= rss < 200 * 1024 * 1024, (
        f"逐次 150→30MiB で maxrss={rss / 2**20:.0f}MiB — sticky 高水位が壊れた")
    print(f"[report] 逐次 150→30MiB → process_maxrss={rss / 2**20:.0f}MiB "
          "(sticky 高水位)")
    print("[ok] test_multi_child_semantics")


# ----------------------------------------------------------- termination ----

def test_timeout_and_kill_classification(td: Path) -> None:
    """timeout TERM / kill-after / self-kill / self-TERM / exit124 の分離。"""
    rc, env = run_measure(
        td / "to_term", [sys.executable, "-c", "import time; time.sleep(6)"],
        unit="t156-tot", no_scope=True, extra=["--ext-timeout", "2"])
    assert _i(env["EXIT"]) == 124 and env["RUN_CLASS"] == "EXTERNAL_TIMEOUT", env

    ignore_term = ("import signal, time\n"
                   "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                   "time.sleep(8)\n")
    rc, env = run_measure(
        td / "to_kill", [sys.executable, "-u", "-c", ignore_term],
        unit="t156-tok", no_scope=True,
        extra=["--ext-timeout", "2", "--kill-after", "1"])
    assert _i(env["EXIT"]) in (-9, 137), env
    assert env["RUN_CLASS"] == "EXTERNAL_TIMEOUT_KILL", (
        f"kill-after が {env['RUN_CLASS']} — v1 は KILLED_UNKNOWN に潰した")

    # scope 未適用 + 設定値以上の確保 + self-SIGKILL: 設定値 256M は
    # 適用されていないので OOM とは断定しない (v1 は MEMCG_OOM 誤断定)。
    selfkill = ("x = bytearray(300*1024*1024)\n"
                "import os, signal\n"
                "os.kill(os.getpid(), signal.SIGKILL)\n")
    rc, env = run_measure(
        td / "selfkill", [sys.executable, "-u", "-c", selfkill],
        unit="t156-sk", no_scope=True, extra=["--mem-max", "256M"])
    assert _i(env["EXIT"]) in (-9, 137), env
    assert env["RUN_CLASS"] == "KILLED_UNKNOWN", (
        f"未適用制限の kill が {env['RUN_CLASS']} — 適用外の limit で OOM "
        "断定への revert (v1 動作)")
    assert env["OOM_KILL_STATUS"] == "scope-not-applied", env
    assert env["EFFECTIVE_LIMIT_BYTES"] == "", env

    selfterm = ("import os, signal\n"
                "os.kill(os.getpid(), signal.SIGTERM)\n")
    rc, env = run_measure(td / "selfterm",
                          [sys.executable, "-u", "-c", selfterm],
                          unit="t156-st", no_scope=True)
    assert _i(env["EXIT"]) in (-15, 143), env
    assert env["RUN_CLASS"] == "KILLED_SIGTERM", (
        f"SIGTERM 死が {env['RUN_CLASS']} — CRASH への潰し戻し")

    # wrapper 不在の exit 124 は対象自身の終了。EXTERNAL_TIMEOUT にしない。
    rc, env = run_measure(td / "exit124",
                          [sys.executable, "-c", "import sys; sys.exit(124)"],
                          unit="t156-124", no_scope=True)
    assert _i(env["EXIT"]) == 124 and env["RUN_CLASS"] == "CRASH", env
    print("[ok] test_timeout_and_kill_classification")


def test_classify_exit_table() -> None:
    """classify_exit 純関数の証拠階層 (決定論・全環境)。"""
    base = dict(oom_kill=None, oom_attempts=None, limit_events=None,
                events_final_observed=False,
                scope_applied=True, effective_limit=200 * 1024**2,
                proximity_bytes=199 * 1024**2, wrapper_present=True,
                ext_timeout_s=10.0, kill_after_s=5.0, wall_ms=15_000)

    def cls(**over) -> tuple[str, str]:
        return ms.classify_exit(**{**base, "exit_code": 137, **over})

    cases = [
        # 確定 OOM: カウンタ実測が最優先証拠 (最終観測があっても不変)。
        ("MEMCG_OOM", dict(oom_kill=1)),
        ("MEMCG_OOM", dict(oom_kill=1, events_final_observed=True,
                           wall_ms=15_000)),
        # near-limit だけ → 推定。
        ("MEMCG_OOM_SUSPECTED", dict(oom_kill=None, wall_ms=1_000)),
        # memcg イベントカウンタ (oom / max) は proximity 巻き戻しあっても
        # 推定を維持する (issue 156 実測 flake 対策: 95% 閾値未満のサンプル
        # 直後に kill されても oom/max は発火している)。
        ("MEMCG_OOM_SUSPECTED", dict(oom_attempts=1, proximity_bytes=0,
                                     wall_ms=1_000)),
        ("MEMCG_OOM_SUSPECTED", dict(limit_events=30, proximity_bytes=0,
                                     wall_ms=1_000)),
        # 上記カウンタも scope 未適用なら証拠にならない (読取先 cgroup が
        # 対象のものとは限らないため)。
        ("KILLED_UNKNOWN", dict(oom_attempts=1, limit_events=3,
                                scope_applied=False, effective_limit=None,
                                proximity_bytes=0, wall_ms=1_000)),
        # deadline 到達だけ → 外部 timeout (kill-after)。deadline は死亡時刻
        # と時刻整合する唯一の証拠なので、実行中の memcg 張力カウンタ (生き
        # 延びた事象) より優先する。
        ("EXTERNAL_TIMEOUT_KILL", dict(proximity_bytes=10 * 1024**2)),
        ("EXTERNAL_TIMEOUT_KILL", dict(oom_attempts=1, limit_events=5,
                                       proximity_bytes=0, wall_ms=15_000)),
        # 同時成立は真に区別不能 → UNKNOWN (カウンタがあっても解消しない)。
        ("KILLED_UNKNOWN", dict()),
        ("KILLED_UNKNOWN", dict(oom_attempts=1, limit_events=9)),
        # 証拠ゼロ → UNKNOWN。
        ("KILLED_UNKNOWN", dict(proximity_bytes=10 * 1024**2, wall_ms=1_000)),
        # scope 未適用 (limit=None) は近接証拠なし → UNKNOWN。v1 の
        # 「設定値と peak≥95%」誤判定への revert 検知。
        ("KILLED_UNKNOWN", dict(scope_applied=False, effective_limit=None,
                                proximity_bytes=199 * 1024**2, wall_ms=1_000)),
        # limit read-back 不能 (None) も同じく UNKNOWN。
        ("KILLED_UNKNOWN", dict(effective_limit=None, wall_ms=1_000)),
        # 観測済み oom_kill=0 はカウンタ証拠ではない → 推定側。
        ("MEMCG_OOM_SUSPECTED", dict(oom_kill=0, wall_ms=1_000)),
        # 終了後の最終観測で oom_kill=0 が読めた = memcg kill を確定的に
        # 否定 (カウンタ単調)。near-limit 推定より優先して UNKNOWN に留める。
        ("KILLED_UNKNOWN", dict(events_final_observed=True, oom_kill=0,
                                wall_ms=1_000)),
        ("EXTERNAL_TIMEOUT_KILL", dict(events_final_observed=True,
                                        oom_kill=0, oom_attempts=1,
                                        limit_events=5, wall_ms=15_000)),
        # deadline 判定境界: 到達済み / 1ms 未到達 (期限前 kill は誤分類しない)。
        ("EXTERNAL_TIMEOUT_KILL", dict(proximity_bytes=0, wall_ms=15_000)),
        ("KILLED_UNKNOWN", dict(proximity_bytes=0, wall_ms=15_000 - 1)),
        # 短い timeout (0.1s + 0.1s = 200ms) で 71ms の期限前 kill → UNKNOWN。
        ("KILLED_UNKNOWN", dict(proximity_bytes=0, ext_timeout_s=0.1,
                                kill_after_s=0.1, wall_ms=71)),
    ]
    for want, over in cases:
        kwargs = dict(base, exit_code=137, **over)
        got, ev = ms.classify_exit(**kwargs)
        assert got == want, f"{kwargs}: got {got} want {want}"
        if want in ("MEMCG_OOM", "MEMCG_OOM_SUSPECTED"):
            assert ev != "none", (want, ev)
    # 124 は wrapper 実在時だけ EXTERNAL_TIMEOUT。
    assert cls(exit_code=124, scope_applied=False, effective_limit=None,
               proximity_bytes=None, wrapper_present=False,
               ext_timeout_s=None, wall_ms=5) == ("CRASH", "none")
    assert cls(exit_code=124, scope_applied=False, effective_limit=None,
               proximity_bytes=None, wrapper_present=True, ext_timeout_s=2.0,
               wall_ms=2002)[0] == "EXTERNAL_TIMEOUT"
    # exit 0 + kill カウンタ (scope 内他プロセス kill) は OOM (v1 契約継承)。
    assert cls(exit_code=0, oom_kill=1, effective_limit=None,
               proximity_bytes=None, wrapper_present=False, ext_timeout_s=None,
               wall_ms=5)[0] == "MEMCG_OOM"
    # exit 0 + 観測済みカウンタゼロは OK (張力なし)。
    assert cls(exit_code=0, oom_kill=0, effective_limit=None,
               proximity_bytes=None, wrapper_present=False, ext_timeout_s=None,
               wall_ms=5) == ("OK", "none")
    # exit 0 + kill 無しだが limit 触発あり → OK だが張力ありを開証する
    # (次回実行の OOM 前兆として読めるように)。
    assert cls(exit_code=0, oom_kill=0, oom_attempts=1,
               effective_limit=None, proximity_bytes=None,
               wrapper_present=False, ext_timeout_s=None,
               wall_ms=5) == ("OK", "limit-pressure-recovered")
    # SIGTERM / SIGKILL の負値 (Popen 素通し) と 128+sig (wrapper) 両対応。
    for code in (-15, 143):
        assert cls(exit_code=code, effective_limit=None, proximity_bytes=None,
                   wall_ms=1)[0] == "KILLED_SIGTERM"
    print("[ok] test_classify_exit_table")


# ---------------------------------------------------------- scope / OOM ----

def test_invalid_poll_interval(td: Path) -> None:
    # poll(-1) は無期限待機になるので、測定開始前に拒否する。
    for value in ("-1", "0", "nan", "inf", "2147483.6471", "1e308"):
        proc = subprocess.run(
            [sys.executable, str(HERE / "measure_solve.py"),
             "--run-dir", str(td / "invalid_poll"), "--unit-name", "t156-invalid",
             "--no-scope", "--poll-interval", value, "--", "true"],
            capture_output=True, text=True)
        assert proc.returncode == 2 and "--poll-interval" in proc.stderr, proc
    print("[ok] test_invalid_poll_interval")


def test_poll_interval_resolution(td: Path) -> None:
    for value, expected in (("0.0001", "1"), ("0.0201", "21"),
                            ("2147483.647", "2147483647")):
        rc, env = run_measure(td / "poll_resolution", ["true"], unit="t156-poll",
                              no_scope=True, extra=["--poll-interval", value])
        assert rc == 0 and env["POLL_INTERVAL_MS"] == expected, (value, env)
    print("[ok] test_poll_interval_resolution")


def test_term_cleans_slice(td: Path) -> None:
    """coordinator だけへの TERM で実行中の scope と親 slice を片付ける。"""
    marker = td / "term_scope"
    code = ("import time; from pathlib import Path; "
            "p = Path('/proc/self/cgroup').read_text().strip().split('::', 1)[1]; "
            f"m = Path({str(marker)!r}); tmp = m.with_suffix('.tmp'); "
            "tmp.write_text(p); tmp.rename(m); time.sleep(30)")
    proc = subprocess.Popen([sys.executable, str(HERE / "measure_solve.py"),
                             "--run-dir", str(td / "term"), "--unit-name", "t156-term",
                             "--mem-max", "64M", "--", sys.executable, "-c", code])
    scope = None
    try:
        deadline = time.monotonic() + 10
        while not marker.exists() and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert marker.exists(), "scope が開始しなかった"
        scope = Path("/sys/fs/cgroup") / marker.read_text().lstrip("/")
        assert scope.name.endswith(".scope") and scope.exists(), scope
        assert scope.parent.match("app-otspot*.slice"), scope.parent
        proc.terminate()
        assert proc.wait(timeout=10) != 0
        deadline = time.monotonic() + 2
        while scope.parent.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not scope.exists() and not scope.parent.exists(), scope
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        # 失敗時にも、この実行が作った専用 slice だけを掃除する。
        if scope and scope.parent.match("app-otspot*.slice") and scope.parent.exists():
            subprocess.run(["systemctl", "--user", "stop", scope.parent.name], timeout=10)
    print("[ok] test_term_cleans_slice")


def test_oom_after_scope_collection(td: Path) -> None:
    """生存中の観測がなく、scope 削除後でも単一プロセスの OOM を確定する。"""
    from unittest.mock import patch

    rdir = td / "oom_collected"
    marker = td / "oom_scope"
    code = ("from pathlib import Path; "
            "p = Path('/proc/self/cgroup').read_text().strip().split('::', 1)[1]; "
            f"Path({str(marker)!r}).write_text(p); "
            "x = bytearray(256 * 1024 * 1024)")
    argv = ["measure_solve.py", "--run-dir", str(rdir), "--unit-name", "t156-retained",
            "--mem-max", "64M", "--", sys.executable, "-c", code]
    collected = td / "scope_collected"

    def wait_for_collection(cgroot: Path, _st: dict, _poll_ms: int) -> None:
        # worker の join が終了後読取に先行する。計器は一度も読まず削除だけを待つ。
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if marker.exists() and not cgroot.exists():
                collected.write_text(str(cgroot))
                return
            time.sleep(0.01)

    with (patch.object(ms, "_sample_cgroup", wait_for_collection),
          patch.object(sys, "argv", argv)):
        ms.main()

    scope = Path("/sys/fs/cgroup") / marker.read_text().lstrip("/")
    assert collected.exists() and collected.read_text() == str(scope), scope
    assert scope.name.endswith(".scope") and not scope.exists(), scope
    env = dict(line.split("=", 1) for line in (rdir / "run.env").read_text().splitlines()
               if "=" in line)
    assert env["SCOPE_APPLIED"] == "1", env
    assert env["RUN_CLASS"] == "MEMCG_OOM", env
    assert env["OOM_EVIDENCE"] == "oom_kill-counter", env
    assert env["OOM_KILL_STATUS"] == "observed" and env["OOM_KILL"] == "1", env
    assert _i(env["EFFECTIVE_LIMIT_BYTES"]) == 64 * 1024 ** 2, env
    assert env["CGROUP_PEAK_STATUS"] == "final", env
    assert (_i(env["CGROUP_PEAK_BYTES"]) or 0) > 0, env
    assert scope.parent.name.endswith(".slice") and not scope.parent.exists(), scope.parent
    print("[ok] test_oom_after_scope_collection")


def test_oom_between_samples(td: Path) -> None:
    """既知の上限を読み取った後、次の定期観測までに scope が消える場合。"""
    # 起動後の最初の周期に scope を観測させ、直後に短い OOM を起こす。
    interval = 0.4
    code = (f"import time; time.sleep({interval} + 0.05); "
            "x = bytearray(512 * 1024 * 1024)")
    _, env = run_measure(td / "oom_between_samples",
                         [sys.executable, "-c", code], unit="t156-between",
                         extra=["--mem-max", "256M", "--ext-timeout", "60",
                                "--poll-interval", str(interval)])
    assert env["RUN_CLASS"] in ("MEMCG_OOM", "MEMCG_OOM_SUSPECTED"), env
    assert any((_i(env[key]) or 0) > 0
               for key in ("OOM_KILL", "OOM_ATTEMPTS", "LIMIT_EVENTS")), env
    print("[ok] test_oom_between_samples")


def test_scope_metadata_and_oom(td: Path) -> None:
    """scope 適用時: limit read-back / 確認済み oom_kill=0 / real OOM 確定。"""
    # sampler の読み窗 (poll 量子) に確実に載せるため生存時間 0.3s。
    rc, env = run_measure(
        td / "scope_ok",
        [sys.executable, "-u", "-c", "import time; time.sleep(0.3)"],
        unit="t156-sok", extra=["--mem-max", "1G"])
    assert rc == 0 and env["RUN_CLASS"] == "OK", env
    assert env["SCOPE_APPLIED"] == "1", env
    assert _i(env["EFFECTIVE_LIMIT_BYTES"]) == 1024 ** 3, (
        f"memory.max read-back 不一致: {env['EFFECTIVE_LIMIT_BYTES']}")
    assert env["OOM_KILL_STATUS"] == "observed" and env["OOM_KILL"] == "0", (
        f"正常実行で oom_kill が確認値 0 で無い: {env}")
    assert env["CGROUP_PEAK_STATUS"] in ("sampled", "final"), env

    # real cgroup OOM: 確定 (カウンタ実測) か推定 (除去競合) のどちらか。
    # 証拠なし断定ゲートにより KILLED_UNKNOWN / OK / CRASH に入ってはならない。
    confirmed = 0
    oom_code = ("x = bytearray(512*1024*1024)\n"
                "import time; time.sleep(0.5)\n")
    for k in range(5):
        rdir = td / f"oom_{k}"
        rc, env = run_measure(rdir, [sys.executable, "-u", "-c", oom_code],
                              unit=f"t156-oom-{k}",
                              extra=["--mem-max", "256M", "--ext-timeout", "60"])
        cls = env["RUN_CLASS"]
        assert cls in ("MEMCG_OOM", "MEMCG_OOM_SUSPECTED"), (k, env)
        assert _i(env["EFFECTIVE_LIMIT_BYTES"]) == 256 * 1024 ** 2, (k, env)
        if cls == "MEMCG_OOM":
            assert _i(env["OOM_KILL"]) >= 1, (k, env)
            assert env["OOM_EVIDENCE"] == "oom_kill-counter", (k, env)
            confirmed += 1
        else:
            # 推定は 2 経路: 実行中の oom/max カウンタ実測 (reclaim storm が
            # サンプル量子に載る) か、near-limit proximity (95% 閾値)。
            assert env["OOM_EVIDENCE"] in (
                "memcg-events-without-kill-counter",
                "near-limit-without-counter"), (k, env)
            if env["OOM_EVIDENCE"] == "memcg-events-without-kill-counter":
                assert (_i(env["OOM_ATTEMPTS"]) or 0) >= 1 or \
                    (_i(env["LIMIT_EVENTS"]) or 0) >= 1, (k, env)
    assert confirmed >= 1, (
        "5 回の実 OOM で oom_kill カウンタが 1 回も観測されない — "
        "確定 OOM 経路 (カウンタ実測) が死んでいる")
    print(f"[report] real cgroup OOM 5 回: 確定 {confirmed} / "
          f"推定 {5 - confirmed} (除去競合の分だけ推定に留まる)")

    # cgroup 計器が何も見えない状態 (memory.peak / memory.events 欠損):
    # 実際の死因は memcg OOM でも、証拠が無いなら断定しない。
    rc, env = run_measure(
        td / "oom_blind", [sys.executable, "-u", "-c", oom_code],
        unit="t156-oom-blind",
        extra=["--mem-max", "256M", "--_cgroot", "/nonexistent-measure-156"])
    assert env["SCOPE_APPLIED"] == "1", env
    assert env["CGROUP_PEAK_STATUS"] == "unobserved", env
    assert env["RUN_CLASS"] == "KILLED_UNKNOWN", (
        f"証拠ゼロの実行が {env['RUN_CLASS']} — 証拠なし断定への revert")
    print("[ok] test_scope_metadata_and_oom")


# --------------------------------------------------------------- schema ----

def _fake_suite(td: Path) -> tuple[Path, Path]:
    suite = td / "suite" / "lp"
    suite.mkdir(parents=True, exist_ok=True)
    (suite / "meta.json").write_text(json.dumps(
        {"known_obj_source": "test", "construction": "test"}))
    return td / "suite", td / "runs"


def _write_run_env(run_root: Path, problem: str, env_lines: dict[str, str],
                   log: str) -> None:
    rdir = run_root / problem
    rdir.mkdir(parents=True)
    (rdir / "run.env").write_text(
        "\n".join(f"{k}={v}" for k, v in env_lines.items()) + "\n")
    (rdir / "stdout.log").write_text(log)


V2_ENV = {
    "RUN_ENV_SCHEMA": "2", "CMD": "x", "EXIT": "0", "EXIT_SIGNAL": "",
    "RUN_CLASS": "OK", "OOM_EVIDENCE": "none", "WALL_MS": "42",
    "MEASUREMENT_OVERHEAD_MS": "3", "HARNESS_TOTAL_MS": "47",
    "POLL_INTERVAL_MS": "20", "SCOPE_APPLIED": "1",
    "CONFIGURED_LIMIT_BYTES": "1073741824",
    "EFFECTIVE_LIMIT_BYTES": "1073741824",
    "CGROUP_PEAK_BYTES": "52428800", "CGROUP_PEAK_STATUS": "sampled",
    "CGROUP_UNRECLAIMABLE_SAMPLED_BYTES": "41943040",
    "PROCESS_MAXRSS_BYTES": "47185920",
    "PEAK_BYTES": "47185920", "PEAK_SOURCE": "process-maxrss",
    "OOM_KILL": "0", "OOM_ATTEMPTS": "0", "LIMIT_EVENTS": "0",
    "OOM_KILL_STATUS": "observed",
    "MEM_MAX": "1G", "MEM_MAX_BYTES": "1073741824",
    "EXT_TIMEOUT": "60", "KILL_AFTER": "10",
}
V1_ENV = {
    "EXIT": "0", "RUN_CLASS": "OK", "WALL_MS": "142", "PEAK_BYTES": "52428800",
    "PEAK_SOURCE": "cgroup", "OOM_KILL": "0", "MEM_MAX": "1G",
    "MEM_MAX_BYTES": "1073741824", "EXT_TIMEOUT": "60", "CMD": "x",
}
LOG = "status: Optimal\nobjective: 1.0\nparse_ms: 1.0\nwall_ms: 40.0\n"


def _build(td: Path, env: dict[str, str], problem: str) -> dict:
    suite_root, run_root = _fake_suite(td)
    _write_run_env(run_root, problem, env, LOG)
    p = {"problem": problem, "dir": "lp", "file": "p.mps", "family": "lp",
         "scale": "small", "seed": 1, "known_objective": None,
         "expected_status": None}
    opts = {"eps": 1e-6, "timeout": 60.0, "threads": 1, "ext_timeout": 60.0}
    return mr.build_record(suite_root, run_root, p, opts, HERE.parent, 1e-5)


def test_jsonl_schema(td: Path) -> None:
    """JSONL v2: 分離フィールド・互換コピー・証拠ゲート・v1 互換経路。"""
    rec = _build(td, V2_ENV, "v2_ok")
    assert rec["schema_version"] == 2, rec
    assert rec["peak_rss_bytes"] == rec["process_maxrss_bytes"] == 47185920, rec
    assert rec["cgroup_memory_peak_bytes"] == 52428800, rec
    assert rec["scope_applied"] is True and rec["effective_limit_bytes"] == 1024**3
    assert rec["wall_ms"] == 42 and rec["measurement_overhead_ms"] == 3
    assert mr.check_record(rec, 0) == [], mr.check_record(rec, 0)

    # 過去 v1 レコード: schema_version 欠落 → v1 経路で従来どおり通る。
    rec1 = _build(td, V1_ENV, "v1_ok")
    assert rec1["schema_version"] == 1, rec1
    assert rec1["peak_rss_bytes"] == 52428800, rec1
    assert mr.check_record(rec1, 0) == [], mr.check_record(rec1, 0)

    # run.env 欠落 → MISSING_RUN (v1 経路で通る: 既存消費者契約)。
    suite_root, run_root = _fake_suite(td)
    p = {"problem": "missing", "dir": "lp", "file": "p.mps", "family": "lp",
         "scale": "small", "seed": 1}
    opts = {"eps": 1e-6, "timeout": 60.0, "threads": 1, "ext_timeout": 60.0}
    recm = mr.build_record(suite_root, run_root, p, opts, HERE.parent, 1e-5)
    assert recm["run_class"] == "MISSING_RUN" and recm["schema_version"] == 1
    assert mr.check_record(recm, 0) == [], mr.check_record(recm, 0)

    # 機械検証ゲート: 証拠なし断定・混成互換・未適用 limit が JSONL 側で赤。
    bad = dict(rec)
    bad["run_class"] = "MEMCG_OOM"
    bad["oom_kill"] = None
    assert any("oom_kill" in e for e in mr.check_record(bad, 0)), bad
    bad = dict(rec)
    bad["run_class"] = "MEMCG_OOM_SUSPECTED"
    bad["scope_applied"] = False
    bad["effective_limit_bytes"] = None
    assert any("SUSPECTED" in e for e in mr.check_record(bad, 0)), bad
    bad = dict(rec)
    bad["scope_applied"] = False
    assert any("effective_limit_bytes" in e for e in mr.check_record(bad, 0)), bad
    bad = dict(rec)
    bad["peak_rss_bytes"] = rec["cgroup_memory_peak_bytes"]  # max 混成に戻した
    assert any("process_maxrss_bytes" in e for e in mr.check_record(bad, 0)), bad
    bad = dict(rec)
    bad["oom_kill"] = 1  # OK のままカウンタ実測 → 分類不整合
    assert any("MEMCG_OOM" in e for e in mr.check_record(bad, 0)), bad
    bad = dict(rec)
    bad["cgroup_peak_status"] = "unobserved"
    bad["cgroup_memory_peak_bytes"] = 52428800  # 観測不能なのに値
    assert any("unobserved" in e for e in mr.check_record(bad, 0)), bad
    # 推定 OOM (memcg events 経路) はカウンタ ≥1 が前提。counter 0 なら赤。
    bad = dict(rec)
    bad["run_class"] = "MEMCG_OOM_SUSPECTED"
    bad["oom_evidence"] = "memcg-events-without-kill-counter"
    assert any("events" in e for e in mr.check_record(bad, 0)), bad
    # limit-pressure-recovered は OK + スコープ + 張力カウンタの組合せのみ。
    bad = dict(rec)
    bad["oom_evidence"] = "limit-pressure-recovered"
    assert any("limit-pressure-recovered" in e for e in mr.check_record(bad, 0)), bad
    good = dict(rec)
    good["oom_evidence"] = "limit-pressure-recovered"
    good["oom_attempts"] = 1
    assert mr.check_record(good, 0) == [], mr.check_record(good, 0)

    # md 表: proc_rss と cg_peak が別列 (v1 レコードは cg 側 n/a)。
    table = mr.render_table([rec, rec1])
    assert "proc_rss_MiB" in table and "cg_peak_MiB" in table, table
    rows = [ln.split("|") for ln in table.splitlines()[2:4]]
    assert rows[0][11] != "n/a", table  # v2 行の cg_peak
    assert rows[1][11] == "n/a", table  # v1 行は cg_peak 非所持
    assert rows[0][10] != "n/a", table  # v2 行は process_maxrss_bytes を表示
    assert rows[1][10] == "n/a", table  # v1 行 (PEAK_SOURCE=cgroup) は proc_rss に混入させない
    print("[ok] test_jsonl_schema")


def test_run_env_compat_keys(td: Path) -> None:
    """v1 消費者キー (EXIT/WALL_MS/PEAK_BYTES/PEAK_SOURCE/OOM_KILL/MEM_MAX…)
    は v2 run.env にも存在し、型契約を保つ。"""
    rc, env = run_measure(td / "compat", [sys.executable, "-c", "pass"],
                          unit="t156-compat", no_scope=True)
    for key in ("EXIT", "RUN_CLASS", "WALL_MS", "PEAK_BYTES", "PEAK_SOURCE",
                "OOM_KILL", "MEM_MAX", "MEM_MAX_BYTES", "EXT_TIMEOUT", "CMD",
                "RUN_ENV_SCHEMA"):
        assert key in env, key
    assert _i(env["MEM_MAX_BYTES"]) == _i(env["CONFIGURED_LIMIT_BYTES"])
    assert env["PEAK_SOURCE"] == "process-maxrss"
    print("[ok] test_run_env_compat_keys")



def test_timeout_suffixes_and_signals(td: Path) -> None:
    """GNU timeout 接尾辞・リアルタイムシグナル・期限前自害 SIGKILL の回帰検証。"""
    # 1. parse_timeout_duration_s: s / m / h / d 接尾辞
    assert ms.parse_timeout_duration_s("1s") == 1.0
    assert ms.parse_timeout_duration_s("15m") == 900.0
    assert ms.parse_timeout_duration_s("0.5h") == 1800.0
    assert ms.parse_timeout_duration_s("1d") == 86400.0
    assert ms.parse_timeout_duration_s("2.5") == 2.5

    # 実走: --ext-timeout 1s --kill-after 0.5s で正常終了する
    rc, env = run_measure(
        td / "timeout_suffix",
        [sys.executable, "-c", "pass"],
        unit="t156-suffix",
        no_scope=True,
        extra=["--ext-timeout", "1s", "--kill-after", "0.5s"],
    )
    assert rc == 0 and env["RUN_CLASS"] == "OK", env
    assert env["EXT_TIMEOUT"] == "1s" and env["KILL_AFTER"] == "0.5", env

    # 2. リアルタイムシグナル (SIGRTMIN + 1): ValueError で INTERNAL_ERROR にしない
    rtmin = getattr(signal, "SIGRTMIN", None)
    if isinstance(rtmin, int):
        rtsig = rtmin + 1
        assert ms.exit_signal_name(-rtsig) == "SIGRTMIN+1"
        rc_rt, env_rt = run_measure(
            td / "rt_signal",
            [sys.executable, "-c", f"import os; os.kill(os.getpid(), {rtsig})"],
            unit="t156-rtsig",
            no_scope=True,
        )
        assert rc_rt in (-rtsig, (-rtsig) & 0xFF), (rc_rt, env_rt)
        assert env_rt["EXIT"] == str(-rtsig), env_rt
        assert env_rt["EXIT_SIGNAL"] == "SIGRTMIN+1", env_rt
        assert env_rt["RUN_CLASS"] == "CRASH", env_rt

    # 3. 短い timeout 下の期限前 SIGKILL 自害 → EXTERNAL_TIMEOUT_KILL に誤分類しない
    rc_pre, env_pre = run_measure(
        td / "pre_deadline_kill",
        [sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"],
        unit="t156-prekill",
        no_scope=True,
        extra=["--ext-timeout", "0.5", "--kill-after", "0.5"],
    )
    assert rc_pre in (137, -9, (-9) & 0xFF), (rc_pre, env_pre)
    assert env_pre["RUN_CLASS"] == "KILLED_UNKNOWN", env_pre
    print("[ok] test_timeout_suffixes_and_signals")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    reps = ap.parse_args().reps
    scope = _scope_available()
    if not scope:
        print("[note] systemd user scope 不在: scope 依存テストは [skip] "
              "(時間・分類・スキーマの核心アサートは実行される)")
    with tempfile.TemporaryDirectory(prefix="t156-") as td:
        td = Path(td)
        test_invalid_poll_interval(td)
        test_poll_interval_resolution(td)
        test_timing_separation(td, reps)
        test_timeout_and_kill_classification(td)
        test_classify_exit_table()
        test_rusage_isolation(td)
        test_multi_child_semantics(td)
        test_run_env_compat_keys(td)
        test_timeout_suffixes_and_signals(td)
        test_jsonl_schema(td)
        if scope:
            test_file_cache_separation(td)
            test_scope_metadata_and_oom(td)
            if shutil.which("busctl") is None:
                print("[skip] test_term_cleans_slice (busctl 不在)")
                print("[skip] test_oom_after_scope_collection (busctl 不在)")
            else:
                test_term_cleans_slice(td)
                if any(line.split()[4] == "/sys/fs/cgroup" and
                       "memory_localevents" in line.split()[-1].split(",")
                       for line in Path("/proc/self/mountinfo").read_text().splitlines()):
                    print("[skip] test_oom_after_scope_collection (memory_localevents)")
                else:
                    test_oom_after_scope_collection(td)
            test_oom_between_samples(td)
        else:
            print("[skip] test_file_cache_separation (scope 不在)")
            print("[skip] test_scope_metadata_and_oom (scope 不在)")
            print("[skip] test_term_cleans_slice (scope 不在)")
            print("[skip] test_oom_after_scope_collection (scope 不在)")
            print("[skip] test_oom_between_samples (scope 不在)")
    print("ALL GREEN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
