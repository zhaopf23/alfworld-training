"""Run one method at a time. Recover only from confirmed device-memory failures."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

from protocol import ROOT
from experiment import WORK

# (forward concurrency per GPU, token cap). Backward is already at one.
TIERS = [(2, 2048), (1, 2048), (1, 1024), (1, 512)]


def selected_name(name, level):
    batch, limit = TIERS[level]
    return name if level == 0 else f"{name}-b{batch}-t{limit}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--method", choices=["grpo", "gigpo"], required=True)
    p.add_argument("--target", type=int, default=5)
    p.add_argument("--profile", choices=["small", "full"], default="small")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--probe-only", action="store_true")
    args = p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", args.name) or args.target not in range(5,151,5):
        p.error("Invalid run name or target. Use multiples of five up to 150.")
    count = int(os.getenv("GPUS", "1"))
    if count not in (1, 2):
        p.error("GPUS must be 1 or 2")
    root = WORK / "webshop-runs"
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".one-method.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.exit(2, "Another WebShop run is active. Finish it before starting another method.\n")
        launch(root, args, count)


def launch(root, args, count):
    state = root / f"{args.name}.tier.json"
    current = json.loads(state.read_text())["level"] if state.exists() else 0
    cmd = [sys.executable, "-u"]
    if count == 2:
        cmd += ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2", "--max-restarts=0"]
    for level in range(current, len(TIERS)):
        batch, limit = TIERS[level]
        name = selected_name(args.name, level)
        folder = root / name / args.method
        has_five = any((folder / "checkpoints").glob("step-*/resume.pt")) and (folder / "dev-005.json").exists()
        target = 5 if level and not has_five else args.target
        entry = dict(level=level, directory=name, batch=batch, limit=limit,
                     method=args.method, target=target, requested=args.target,
                     time=datetime.now(timezone.utc).isoformat())
        tmp = state.with_suffix(".pending")
        tmp.write_text(json.dumps(entry))
        tmp.replace(state)
        print("Selected", entry, flush=True)
        with tempfile.TemporaryDirectory() as temp:
            marker = Path(temp) / "oom"
            command = cmd + [str(ROOT / "webshop/train.py"), "--name", name, "--method", args.method,
                     "--target", str(target), "--seed", str(args.seed), "--profile", args.profile,
                     "--batch", str(batch), "--limit", str(limit)]
            if args.probe_only:
                command += ["--probe-only"]
            result = subprocess.run(command, env={**os.environ, "SHOP_OOM_MARKER": str(marker)})
            retry = marker.exists()
            entry.update(exit_code=result.returncode, memory_failure=retry, probe=args.probe_only)
            with (root / f"{args.name}.attempts.jsonl").open("a") as log:
                print(json.dumps(entry), file=log)
        if result.returncode == 0:
            print("Output", folder, flush=True)
            if target != args.target and not args.probe_only:
                print("Configuration changed. Inspect step 5 first, then resubmit the requested target.")
            return
        if not retry:
            raise SystemExit(result.returncode)
        print("CUDA memory limit reached. Exited workers and retained prior results.", flush=True)
    raise SystemExit("At minimum safe shape (1, 512). Stop and inspect device usage; do not shrink group size.")


if __name__ == "__main__":
    main()
