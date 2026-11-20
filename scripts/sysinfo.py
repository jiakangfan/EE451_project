#!/usr/bin/env python3
"""Read-only system probes used by the run scripts.

Nothing here starts GPU work or signals any process.  Every subcommand only *reads*
(`nvidia-smi` queries, `ps`, `ss`/`lsof`, a loopback bind test, load average, disk usage).

    sysinfo.py snapshot --gpus 0,1,2 --out DIR/pre.json        # always exit 0 (errors recorded)
    sysinfo.py check    --gpus 0,1,2                           # 0 idle, 11 busy, 3 nvidia-smi failed
    sysinfo.py ports    --ports 8000,8001                      # 0 free, 10 taken
    sysinfo.py foreign  --gpus 0,1,2 --pgids 123,456           # JSON list of foreign compute apps
    sysinfo.py release  --gpus 0,1,2 --baseline pre.json --timeout 90 [--pgids ...]   # 0 / 14
    sysinfo.py load1                                           # prints 1-min load average

`NVIDIA_SMI` (env) overrides the nvidia-smi binary (tests use a stub).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time

NVSMI = os.environ.get("NVIDIA_SMI", "nvidia-smi")
IDLE_MEM_MIB = int(os.environ.get("GPU_IDLE_MEM_MIB", "1024"))
IDLE_UTIL_PCT = int(os.environ.get("GPU_IDLE_UTIL_PCT", "5"))


def _run(cmd: list[str], timeout: float = 30) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _num(s: str):
    s = s.strip()
    try:
        return int(float(s))
    except ValueError:
        return None  # "[N/A]", "[Not Supported]"


def query_gpus() -> list[dict]:
    r = _run([NVSMI, "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu",
              "--format=csv,noheader,nounits"])
    if r.returncode != 0:
        raise RuntimeError(f"nvidia-smi --query-gpu failed (rc={r.returncode}): {r.stderr.strip()}")
    rows = []
    for line in r.stdout.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 6:
            continue
        rows.append({"index": int(p[0]), "uuid": p[1], "name": p[2], "mem_used_mib": _num(p[3]),
                     "mem_total_mib": _num(p[4]), "util_pct": _num(p[5])})
    return rows


def query_apps() -> list[dict]:
    r = _run([NVSMI, "--query-compute-apps=gpu_uuid,pid,used_memory,process_name",
              "--format=csv,noheader,nounits"])
    if r.returncode != 0:
        raise RuntimeError(f"nvidia-smi --query-compute-apps failed (rc={r.returncode}): {r.stderr.strip()}")
    rows = []
    for line in r.stdout.strip().splitlines():
        if not line.strip() or "No running" in line:
            continue
        p = [x.strip() for x in line.split(",", 3)]
        if len(p) < 2:
            continue
        rows.append({"gpu_uuid": p[0], "pid": _num(p[1]), "used_mib": _num(p[2]) if len(p) > 2 else None,
                     "name": p[3] if len(p) > 3 else ""})
    return rows


def pid_pgid_map() -> dict[int, int]:
    r = _run(["ps", "-A", "-o", "pid=,pgid="])
    out = {}
    for line in r.stdout.splitlines():
        p = line.split()
        if len(p) == 2 and p[0].isdigit() and p[1].isdigit():
            out[int(p[0])] = int(p[1])
    return out


def load1() -> float:
    return round(os.getloadavg()[0], 2)


def snapshot(gpu_ids: list[int], repo: str) -> dict:
    snap: dict = {"ts": time.time(), "target_gpus": gpu_ids}
    try:
        snap["gpus"] = query_gpus()
        snap["compute_apps"] = query_apps()
        full = _run([NVSMI])
        snap["nvidia_smi_text"] = full.stdout
    except (OSError, RuntimeError, subprocess.SubprocessError) as e:
        snap["nvidia_smi_error"] = str(e)
    try:
        snap["uptime"] = _run(["uptime"]).stdout.strip()
    except OSError as e:
        snap["uptime"] = f"error: {e}"
    snap["loadavg"] = [round(x, 2) for x in os.getloadavg()]
    snap["disk_free_gb"] = round(shutil.disk_usage(repo).free / 1e9, 1)
    return snap


def target_problems(gpu_ids: list[int], own_pgids: set[int] | None = None) -> tuple[list[str], list[dict]]:
    """Problems on the target GPUs.  Raises RuntimeError if nvidia-smi is unusable."""
    own_pgids = own_pgids or set()
    gpus = {g["index"]: g for g in query_gpus()}
    apps = query_apps()
    pg = pid_pgid_map() if own_pgids else {}
    problems, foreign = [], []
    for i in gpu_ids:
        g = gpus.get(i)
        if g is None:
            problems.append(f"GPU {i}: not reported by nvidia-smi")
            continue
        mine = [a for a in apps if a["gpu_uuid"] == g["uuid"]]
        for a in mine:
            if a["pid"] is not None and pg.get(a["pid"]) in own_pgids:
                continue
            foreign.append({**a, "gpu_index": i})
            problems.append(f"GPU {i}: compute process pid={a['pid']} name={a['name']!r} mem={a['used_mib']} MiB")
        if not own_pgids:
            if g["mem_used_mib"] is not None and g["mem_used_mib"] > IDLE_MEM_MIB:
                problems.append(f"GPU {i}: memory.used={g['mem_used_mib']} MiB > {IDLE_MEM_MIB} MiB")
            if g["util_pct"] is not None and g["util_pct"] > IDLE_UTIL_PCT:
                problems.append(f"GPU {i}: utilization={g['util_pct']}% > {IDLE_UTIL_PCT}%")
    return problems, foreign


def port_status(port: int) -> str | None:
    """Return a description of whoever listens on `port`, or None if free.  Never picks another port."""
    if shutil.which("ss"):
        r = _run(["ss", "-Hltnp", f"sport = :{port}"])
        if r.stdout.strip():
            return "ss: " + r.stdout.strip().replace("\n", " | ")
    elif shutil.which("lsof"):
        r = _run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"])
        if r.stdout.strip():
            return "lsof: " + r.stdout.strip().replace("\n", " | ")
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # ignore our own TIME_WAIT leftovers
    try:
        s.bind(("127.0.0.1", port))
    except OSError as e:
        return f"bind 127.0.0.1:{port} failed: {e}"
    finally:
        s.close()
    return None


def _ints(csv: str | None) -> list[int]:
    return [int(x) for x in csv.split(",") if x.strip()] if csv else []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("snapshot"); a.add_argument("--gpus", default=""); a.add_argument("--out", required=True)
    a = sub.add_parser("check"); a.add_argument("--gpus", required=True)
    a = sub.add_parser("ports"); a.add_argument("--ports", required=True)
    a = sub.add_parser("foreign"); a.add_argument("--gpus", required=True); a.add_argument("--pgids", default="")
    a = sub.add_parser("release"); a.add_argument("--gpus", required=True); a.add_argument("--baseline", required=True)
    a.add_argument("--timeout", type=float, default=90); a.add_argument("--pgids", default="")
    sub.add_parser("load1")
    args = ap.parse_args(argv)
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    if args.cmd == "snapshot":
        snap = snapshot(_ints(args.gpus), repo)
        tmp = args.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(snap, f, indent=1)
        os.replace(tmp, args.out)
        return 0

    if args.cmd == "load1":
        print(load1())
        return 0

    if args.cmd == "ports":
        bad = 0
        for p in _ints(args.ports):
            who = port_status(p)
            if who:
                bad += 1
                print(f"PORT {p}: TAKEN  ({who})")
            else:
                print(f"PORT {p}: free")
        return 10 if bad else 0

    if args.cmd == "check":
        try:
            problems, _ = target_problems(_ints(args.gpus))
        except (OSError, RuntimeError, subprocess.SubprocessError) as e:
            print(f"GPU CHECK FAILED: cannot query nvidia-smi: {e}")
            return 3
        for i in _ints(args.gpus):
            mine = [p for p in problems if p.startswith(f"GPU {i}:")]
            print(f"GPU {i}: {'BUSY' if mine else 'idle'}")
            for p in mine:
                print(f"    {p}")
        return 11 if problems else 0

    if args.cmd == "foreign":
        try:
            _, foreign = target_problems(_ints(args.gpus), set(_ints(args.pgids)) or {-1})
        except (OSError, RuntimeError, subprocess.SubprocessError) as e:
            print(json.dumps({"error": str(e)}))
            return 3
        print(json.dumps(foreign))
        return 0

    if args.cmd == "release":
        with open(args.baseline) as f:
            base = json.load(f)
        base_mem = {g["index"]: g["mem_used_mib"] for g in base.get("gpus", [])}
        deadline = time.time() + args.timeout
        last = ""
        while True:
            try:
                gpus = {g["index"]: g for g in query_gpus()}
                apps = query_apps()
                pending = []
                for i in _ints(args.gpus):
                    g = gpus.get(i)
                    if g is None:
                        continue
                    n_apps = sum(1 for a in apps if a["gpu_uuid"] == g["uuid"])
                    lim = (base_mem.get(i) or 0) + IDLE_MEM_MIB
                    if n_apps or (g["mem_used_mib"] or 0) > lim:
                        pending.append(f"GPU {i}: apps={n_apps} mem={g['mem_used_mib']} MiB (limit {lim})")
                last = "; ".join(pending)
            except (OSError, RuntimeError, subprocess.SubprocessError) as e:
                last = f"nvidia-smi error: {e}"
                pending = [last]
            if not pending:
                print("GPU memory released")
                return 0
            if time.time() > deadline:
                print(f"GPU memory NOT released after {args.timeout:.0f}s: {last}")
                return 14
            time.sleep(2)
    return 2


if __name__ == "__main__":
    sys.exit(main())
