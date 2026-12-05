#!/usr/bin/env python3
"""RSS/wrapper for run harnesses: /usr/bin/time is not installed on this
host and sudo installs are denied, so the same kernel metric is read from
resource.getrusage(RUSAGE_CHILDREN).ru_maxrss — the per-process high-water
mark reported identically by /usr/bin/time -v ("Maximum resident set size").
NOT a cgroup peak (measurement contract #156 wording preserved).

Usage: rssrun.py PROG ARGS...  ; writes time-v-compatible lines to stderr,
passes the child's exit code through.
"""
import resource
import subprocess
import sys
import time

start = time.monotonic()
rc = subprocess.call(sys.argv[1:])
wall = time.monotonic() - start
ru = resource.getrusage(resource.RUSAGE_CHILDREN)
sys.stderr.write(f"\t Maximum resident set size (kbytes): {ru.ru_maxrss}\n")
sys.stderr.write(f"\t Elapsed (wall clock) time (h:mm:ss or m:ss): "
                 f"{int(wall // 60)}:{wall % 60:04.2f}\n")
sys.stderr.write(f"\t Command: {' '.join(sys.argv[1:])}\n")
sys.exit(rc)
