#!/usr/bin/env python3
"""Matrix driver behind scripts/run_matrix.sh (plan 05 T3, lean).

    matrix.py plan   --config configs/E1.yaml[,configs/E2.yaml] --group A [--configs GLOB[,GLOB]]
                     [--seeds 0[,1]] [--policies p[,q]] [--backend vllm|fake] [--redo-stale]
    matrix.py run    (same arguments)   runs every pending item through scripts/run_one.sh
    matrix.py status --group A

Order: seed outermost (one seed of everything before the next seed), then config files in the order
given, then configs in file order; policies inside one (config, seed) are shuffled deterministically
(sha256 of "<exp>/<config>/<seed>") so a slow drift never always hits the same policy.
Per-config `policies:` lists are honoured (load_gen.Experiment.policies_for).

Static group assignment: all runs of a config stay in one group.  A config that already has valid
results from the other group is skipped (and reported); run_one.sh refuses it as well.

Skip rule: an item with a valid meta.json is done.  If its result_code_hash differs from the current
code/config it is listed as STALE and still skipped, unless --redo-stale.

Stop: `run_matrix.sh stop --group G` creates logs/matrix/G/STOP; the driver exits after the current
run.  SIGTERM (stop --now) is forwarded to the running run_one.sh, whose trap cleans up (exit 30).
Exit codes: 0 all valid | 1 some items invalid after retries | 2 stop requested | 3 blocked.
"""
from __future__ import annotations

import argparse
import fcntl
import fnmatch
import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import load_gen  # noqa: E402
import runmeta  # noqa: E402

LOGS = os.environ.get("LOGS_ROOT", os.path.join(REPO, "logs"))
T_OVER_GUESS_S = 120


def gdir(group: str) -> str:
    return os.path.join(LOGS, "matrix", group)


def out_root(backend: str) -> str:
    return os.path.join(REPO, "results_fake") if backend == "fake" else \
        os.environ.get("RESULTS_ROOT", os.path.join(REPO, "results"))


def shuffled(policies: list, key: str) -> list:
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)
    out = list(policies)
    random.Random(seed).shuffle(out)
    return out


def build_items(a) -> list[dict]:
    files = [f for f in a.config.split(",") if f]
    exps = [(f, load_gen.load_experiment(f)) for f in files]
    globs = [g for g in (a.configs or "").split(",") if g]
    pol_filter = [p for p in (a.policies or "").split(",") if p]
    seeds = sorted(int(s) for s in (a.seeds or "0").split(","))  # default: seed 0 only (contract 6a)
    items = []
    for seed in seeds:
        for f, e in exps:
            if seed not in e.seeds:
                continue
            for name in e.config_names():
                if globs and not any(fnmatch.fnmatch(name, g) for g in globs):
                    continue
                pols = e.policies_for(name)
                if pol_filter:
                    pols = [p for p in pols if p in pol_filter]
                for p in shuffled(pols, f"{e.experiment}/{name}/{seed}"):
                    items.append({"config_file": f, "experiment": e.experiment, "name": name, "policy": p,
                                  "seed": seed})
    return items


def item_state(it: dict, a) -> dict:
    root = out_root(a.backend)
    base = runmeta.result_base(root, it["experiment"], it["name"], it["policy"], it["seed"])
    cfg_dir = os.path.dirname(base)
    other = None
    if os.path.isdir(cfg_dir):
        for fn in os.listdir(cfg_dir):
            if fn.endswith(".meta.json"):
                m = runmeta._load(os.path.join(cfg_dir, fn), {}) or {}
                if m.get("valid") and m.get("group") not in (None, a.group):
                    other = m.get("group")
    meta = runmeta._load(base + ".meta.json")
    st = {"base": base, "other_group": other}
    if meta is None:
        st["state"] = "pending"
    elif not meta.get("valid"):
        st["state"] = "invalid"
    else:
        ns = SimpleNamespace(config=it["config_file"], name=it["name"], policy=it["policy"], seed=it["seed"],
                             backend=a.backend, policy_params=a.policy_params, cost_model=None, overrides=None)
        try:
            cur = runmeta.resolve(ns)["result_code_hash"]
        except SystemExit:
            cur = None
        st["state"] = "stale" if cur and meta.get("result_code_hash") != cur else "done"
    if other and st["state"] != "done":
        st["state"] = "other_group"
    return st


def expected_s(it: dict) -> float:
    try:
        exp = load_gen.load_experiment(it["config_file"])
        c = exp.config(it["name"])
        if c.get("duration_s"):
            return float(c["duration_s"])
    except Exception:  # noqa: BLE001 - estimate only
        pass
    return 300.0


def cmd_plan(a) -> int:
    items = build_items(a)
    n_todo, eta = 0, 0.0
    print(f"matrix plan: group {a.group}  backend {a.backend}  configs {a.config}")
    for i, it in enumerate(items, 1):
        st = item_state(it, a)
        todo = st["state"] in ("pending", "invalid") or (st["state"] == "stale" and a.redo_stale)
        if todo:
            n_todo += 1
            eta += expected_s(it) + T_OVER_GUESS_S
        print(f"{i:4d}  seed={it['seed']}  {it['experiment']}/{it['name']}  {it['policy']:<20} "
              f"{st['state']}{'  -> RUN' if todo else ''}"
              + (f"  (valid results already in group {st['other_group']})" if st["other_group"] else ""))
    print(f"total {len(items)}, to run {n_todo}, estimated {eta / 3600:.1f} h of wall clock")
    return 0


class Driver:
    def __init__(self, a):
        self.a = a
        self.dir = gdir(a.group)
        os.makedirs(self.dir, exist_ok=True)
        self.child: subprocess.Popen | None = None
        self.stop_now = False
        self.status = {"group": a.group, "backend": a.backend, "config": a.config, "state": "running",
                       "started_at": time.time(), "done": 0, "valid": 0, "invalid": 0, "skipped": 0,
                       "current": None, "last": []}

    def write_status(self, **kw):
        self.status.update(kw, updated_at=time.time())
        tmp = os.path.join(self.dir, "status.json.tmp")
        with open(tmp, "w") as f:
            json.dump(self.status, f, indent=1)
        os.replace(tmp, os.path.join(self.dir, "status.json"))

    def progress(self, it, attempt, rc, dur):
        line = "\t".join(str(x) for x in (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), self.a.group,
                                          it["experiment"], it["name"], it["policy"], it["seed"], attempt, rc,
                                          f"{dur:.0f}"))
        with open(os.path.join(self.dir, "progress.log"), "a") as f:
            f.write(line + "\n")
        self.status["last"] = (self.status["last"] + [line])[-10:]

    def on_term(self, signum, _frame):
        self.stop_now = True
        if self.child and self.child.poll() is None:
            self.child.send_signal(signal.SIGTERM)  # our own child; its trap stops its process groups

    def stop_requested(self) -> bool:
        return self.stop_now or os.path.exists(os.path.join(self.dir, "STOP"))

    def run_one(self, it, force: bool) -> int:
        cmd = [os.path.join(HERE, "run_one.sh"), "--config", it["config_file"], "--name", it["name"],
               "--policy", it["policy"], "--seed", str(it["seed"]), "--group", self.a.group,
               "--backend", self.a.backend]
        if self.a.gpus:
            cmd += ["--gpus", self.a.gpus]
        if self.a.policy_params:
            cmd += ["--policy-params", self.a.policy_params]
        if force:
            cmd.append("--force")
        print(f"\n>>> {' '.join(cmd)}", flush=True)
        self.child = subprocess.Popen(cmd, cwd=REPO)
        while True:
            try:
                rc = self.child.wait()
                break
            except KeyboardInterrupt:
                self.stop_now = True  # SIGINT also reached the child via the terminal
        self.child = None
        return rc

    def sleep_interruptible(self, s):
        t_end = time.time() + s
        while time.time() < t_end and not self.stop_requested():
            time.sleep(5)

    def run(self) -> int:
        lock = open(os.path.join(LOGS, "matrix", f"group_{self.a.group}.lock"), "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print(f"another matrix driver holds group {self.a.group}", file=sys.stderr)
            return 3
        try:
            os.remove(os.path.join(self.dir, "STOP"))
        except FileNotFoundError:
            pass
        with open(os.path.join(self.dir, "driver.pid"), "w") as f:
            f.write(str(os.getpid()))
        signal.signal(signal.SIGTERM, self.on_term)
        signal.signal(signal.SIGHUP, self.on_term)
        items = build_items(self.a)
        self.write_status(total=len(items))
        consecutive_invalid, any_invalid = 0, False
        for idx, it in enumerate(items, 1):
            if self.stop_requested():
                self.write_status(state="stopped", current=None)
                print("stop requested: exiting between runs")
                return 2
            st = item_state(it, self.a)
            if st["state"] == "done" or (st["state"] == "stale" and not self.a.redo_stale) \
                    or st["state"] == "other_group":
                if st["state"] != "done":
                    print(f"skip {it['experiment']}/{it['name']}/{it['policy']}_seed{it['seed']}: {st['state']}")
                self.status["skipped"] += 1
                continue
            force = st["state"] == "stale"
            attempt, retries_invalid, retries_dist, retries_start = 0, 0, 0, 0
            while True:
                attempt += 1
                self.write_status(current={**it, "attempt": attempt, "index": idx, "started_at": time.time()})
                t0 = time.time()
                rc = self.run_one(it, force)
                self.progress(it, attempt, rc, time.time() - t0)
                if rc == 0:
                    self.status["valid"] += 1
                    consecutive_invalid = 0
                    break
                if rc == 30 or self.stop_now:
                    self.write_status(state="stopped", current=None)
                    return 2
                if rc == 20 and retries_invalid < 1:
                    retries_invalid += 1
                    continue
                if rc == 21 and retries_dist < 2:
                    retries_dist += 1
                    print("run disturbed by other activity: waiting 10 min (read-only) before retrying")
                    self.sleep_interruptible(600)
                    if self.stop_requested():
                        self.write_status(state="stopped", current=None)
                        return 2
                    continue
                if rc == 12 and retries_start < 1:
                    retries_start += 1
                    continue
                if rc in (20, 21):
                    self.status["invalid"] += 1
                    any_invalid = True
                    consecutive_invalid += 1
                    if consecutive_invalid >= 3:
                        self.write_status(state="blocked", blocked_reason="3 items in a row invalid", current=None)
                        return 3
                    break
                reason = {2: "usage/config error", 10: "port taken", 11: "target GPU busy (do not switch GPUs; "
                          "report to the owner)", 12: "worker startup failed twice", 13: "router startup failed",
                          14: "our GPU memory not released (inspect manually)"}.get(rc, f"run_one exit {rc}")
                self.write_status(state="blocked", blocked_reason=reason, current=None)
                print(f"BLOCKED: {reason}", file=sys.stderr)
                return 3
            self.status["done"] += 1
        self.write_status(state="done", current=None)
        print(f"matrix done: {self.status}")
        return 1 if any_invalid else 0


def cmd_status(a) -> int:
    p = os.path.join(gdir(a.group), "status.json")
    s = runmeta._load(p)
    if not s:
        print(f"no status for group {a.group}")
        return 0
    cur = s.get("current") or {}
    age = time.time() - s.get("updated_at", time.time())
    print(f"group {s['group']} [{s['state']}] {s.get('blocked_reason') or ''} backend={s['backend']} "
          f"config={s['config']}")
    print(f"  total {s.get('total')}  done {s['done']}  valid {s['valid']}  invalid {s['invalid']}  "
          f"skipped {s['skipped']}  (updated {age:.0f}s ago)")
    if cur:
        print(f"  current: #{cur.get('index')} {cur.get('experiment')}/{cur.get('name')} {cur.get('policy')} "
              f"seed {cur.get('seed')} attempt {cur.get('attempt')} running {time.time() - cur['started_at']:.0f}s")
    for ln in s.get("last", [])[-5:]:
        print("  " + ln)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("plan", "run"):
        p = sub.add_parser(nm)
        p.add_argument("--config", required=True, help="comma-separated experiment YAMLs")
        p.add_argument("--group", required=True, choices=["A", "B"])
        p.add_argument("--configs", help="comma-separated config-name globs (static split between groups)")
        p.add_argument("--seeds", help="comma list; default 0 (one seed of everything first)")
        p.add_argument("--policies"); p.add_argument("--gpus")
        p.add_argument("--policy-params"); p.add_argument("--backend", default="vllm", choices=["vllm", "fake"])
        p.add_argument("--redo-stale", action="store_true")
    p = sub.add_parser("status"); p.add_argument("--group", required=True, choices=["A", "B"])
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        return cmd_plan(a)
    if a.cmd == "status":
        return cmd_status(a)
    os.makedirs(os.path.join(LOGS, "matrix"), exist_ok=True)
    return Driver(a).run()


if __name__ == "__main__":
    sys.exit(main())
