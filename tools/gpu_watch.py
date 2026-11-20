#!/usr/bin/env python3
"""Watch ALL GPUs while one of our batches runs; stop OUR processes if someone else starts GPU work.

Owner rule (2026-11-19): "如果中途有人进来跑就把我们的停了" -- if anybody else starts running, stop ours.

    tools/gpu_watch.py --pids-file logs/workers/A/current/pids.tsv --driver-pid 1234 \
        --cap-s 4500 --stop-cmd 'scripts/workers.sh stop --group A' --log results/stage0/G1/watch.log

Every --interval s: list compute apps on every GPU.  An app is "ours" if its pid, or one of its ancestors,
is a pid / process-group leader recorded in the pids file(s) or members file(s) of our run.  Anything else
is foreign.  A foreign app seen twice in a row (or the time cap reached) triggers: run --stop-cmd (which
only signals process groups our scripts recorded), then SIGTERM --driver-pid (our own driver).  Exits when
the driver is gone.  Never signals any other process.
"""
import argparse
import glob
import os
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import sysinfo  # noqa: E402


def recorded(patterns):
    ids = set()
    for pat in patterns:
        for path in glob.glob(pat):
            try:
                for line in open(path):
                    parts = line.rstrip("\n").split("\t")
                    for x in parts[1:3]:
                        if x.strip().isdigit():
                            ids.add(int(x))
            except OSError:
                pass
    return ids


def ancestors(pid):
    out = []
    while pid and pid > 1:
        out.append(pid)
        try:
            with open(f"/proc/{pid}/stat") as f:
                pid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return out


def pgid(pid):
    try:
        return os.getpgid(pid)
    except OSError:
        return None


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pids-file", action="append", default=[], help="glob(s) of pids.tsv / members.tsv")
    ap.add_argument("--driver-pid", type=int, required=True)
    ap.add_argument("--cap-s", type=float, required=True)
    ap.add_argument("--stop-cmd", required=True)
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    t0 = time.time()
    strikes = 0

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}"
        print(line, flush=True)
        with open(a.log, "a") as f:
            f.write(line + "\n")

    def stop(reason):
        log(f"STOPPING OUR RUN: {reason}")
        subprocess.run(a.stop_cmd, shell=True)
        if alive(a.driver_pid):
            os.kill(a.driver_pid, signal.SIGTERM)
        log("our processes stopped; watcher exits")
        sys.exit(1)

    log(f"watching all GPUs; driver pid {a.driver_pid}; cap {a.cap_s:.0f}s")
    while alive(a.driver_pid):
        if time.time() - t0 > a.cap_s:
            stop(f"time cap {a.cap_s:.0f}s reached")
        try:
            apps = sysinfo.query_apps()
            gpus = {g["uuid"]: g["index"] for g in sysinfo.query_gpus()}
        except Exception as e:  # nvidia-smi hiccup: log and keep watching
            log(f"nvidia-smi error: {e}")
            time.sleep(a.interval)
            continue
        # ours = every pid / pgid our scripts recorded, plus the driver itself: anything whose ancestor chain
        # reaches the driver was started by this batch (catches pid files we did not list, e.g. logs/e0/).
        ours = recorded(a.pids_file) | {a.driver_pid}
        foreign = []
        for app in apps:
            pid = app.get("pid")
            if pid is None:
                foreign.append(app)
                continue
            chain = ancestors(pid)
            if any(p in ours for p in chain) or pgid(pid) in ours:
                continue
            foreign.append(app)
        if foreign:
            strikes += 1
            desc = "; ".join(f"GPU {gpus.get(x['gpu_uuid'], '?')} pid={x.get('pid')} {x.get('name')!r} "
                             f"{x.get('used_mib')} MiB" for x in foreign)
            log(f"foreign GPU process (strike {strikes}): {desc}")
            if strikes >= 2:
                stop(f"someone else is using a GPU: {desc}")
        else:
            strikes = 0
        time.sleep(a.interval)
    log("driver finished; watcher exits")


if __name__ == "__main__":
    main()
