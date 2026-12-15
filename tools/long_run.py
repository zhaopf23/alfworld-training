"""Track long-training checkpoints, collect segment evidence and estimate GPU time."""

import argparse
import json
import math
import os
import re
import statistics
from pathlib import Path

from experiment import ROOT, evaluation_path, schedule_path, sha256_file
from smoke_report import adapter_info, sampled_gpu_peaks

CHECKPOINT_PREFIX = "global_step_"
DEFAULT_REPORTS = ROOT / "results/dual-gpu-smoke-2026-12-08"
FIRST_BATCH_CASES = [
    f"{environment}-{size}-{method}"
    for environment, size in (("alfworld", "1.5b"), ("webshop", "1.5b"), ("webshop", "7b"))
    for method in ("grpo", "gigpo")
]


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    pending.replace(path)


def checkpoint_step(run, target, world_size=2):
    train = run / "train"
    root = train / "checkpoints"
    tracker = root / "latest_checkpointed_iteration.txt"
    if not tracker.is_file():
        return 0
    step = int(tracker.read_text())
    if not 1 <= step <= target:
        raise ValueError(f"Invalid checkpoint step {step} in {tracker}")
    name = f"{CHECKPOINT_PREFIX}{step}"
    checkpoint = root / name
    files = [checkpoint / "data.pt", train / "adapters" / name / "adapter_model.safetensors",
             train / "adapters" / name / "adapter_config.json"]
    for rank in range(world_size):
        for state in ("model", "optim", "extra_state"):
            files.append(checkpoint / "actor" / f"{state}_world_size_{world_size}_rank_{rank}.pt")
    missing = [str(path) for path in files if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise ValueError(f"Incomplete full checkpoint at update {step}: {', '.join(missing)}")
    return step


def move_uncommitted(run, attempt, step):
    train = run / "train"
    if step == 0 and train.exists():
        train.rename(attempt / "uncommitted-train")
        return
    for name in ("checkpoints", "adapters"):
        for path in (train / name).glob(f"{CHECKPOINT_PREFIX}*"):
            suffix = path.name.removeprefix(CHECKPOINT_PREFIX)
            if suffix.isdecimal() and int(suffix) > step:
                dest = attempt / "uncommitted" / name
                dest.mkdir(parents=True, exist_ok=True)
                path.rename(dest / path.name)


def prepare(args):
    env = os.environ
    target = int(env["UPDATES"])
    calibration = int(env["CALIBRATION_UPDATES"])
    schedule = schedule_path(args.environment, args.seed, target, int(env["TRAIN_DATA_SIZE"]))
    dev = evaluation_path(args.environment, "dev" if args.environment == "webshop" else "valid_seen")
    settings = {
        "environment": args.environment, "model": args.model, "method": args.method, "seed": args.seed,
        "model_path": env["MODEL_PATH"], "schedule_sha256": sha256_file(schedule),
        "development_manifest_sha256": sha256_file(dev),
        "configuration": {key: env[key] for key in (
            "UPDATES", "CALIBRATION_UPDATES", "TRAIN_DATA_SIZE", "GROUP_SIZE", "VAL_DATA_SIZE", "GEN_BATCH",
            "PPO_MINI_BATCH_SIZE", "MAX_ENV_STEPS", "MAX_PROMPT_LENGTH", "MAX_RESPONSE_LENGTH",
            "ROLLOUT_GPU_MEMORY_UTILIZATION", "WEBSHOP_PROFILE", "SAVE_FREQ", "LONG_EVAL_CASES",
        )},
    }
    marker = args.run / "case.json"
    if marker.is_file():
        if json.loads(marker.read_text()) != settings:
            raise ValueError(f"Inputs changed for {args.run}. Use the original settings or a new LONG_RUN label.")
    else:
        write_json(marker, settings)

    step = checkpoint_step(args.run, target)
    if args.phase == "train" and step < calibration:
        raise ValueError(f"Complete and review the calibration through update {calibration} first; found {step}")

    phase_target = calibration if args.phase == "calibrate" else target
    if args.phase != "eval" and step < phase_target:
        move_uncommitted(args.run, args.attempt, step)
    print(step)


def summarize(args):
    metrics_path = args.attempt / "train-metrics.jsonl"
    metrics_error = None
    updates = []
    if metrics_path.is_file():
        for line in metrics_path.read_text().splitlines():
            try:
                updates.append(json.loads(line))
            except ValueError as exc:
                metrics_error = str(exc)
                break
    peaks = sampled_gpu_peaks(args.attempt / "gpu-train.csv")
    log_path = args.attempt / "train.log"
    with log_path.open(errors="replace") if log_path.is_file() else open(os.devnull) as log:
        oom = any(re.search(r"out of memory|OutOfMemoryError|CUDNN_STATUS_ALLOC_FAILED", line, re.I) for line in log)

    latest, checkpoint_error = None, None
    try:
        latest = checkpoint_step(args.run, int(os.environ["UPDATES"]))
    except (ValueError, OSError) as exc:
        checkpoint_error = str(exc)

    adapter = adapter_info(args.run, args.end) if latest == args.end else {}
    passed = (
        args.train_exit == 0 and not oom and not metrics_error and latest == args.end and len(peaks) == 2
        and [row["update"] for row in updates] == list(range(args.start + 1, args.end + 1))
        and all(math.isfinite(row["seconds"]) and row["seconds"] > 0 for row in updates)
        and adapter.get("finite") and adapter["r"] == 16 and adapter["alpha"] == 16
    )
    free = [card["total_mib"] - card["peak_mib"] for card in peaks.values()]
    rewards = [row["episode_reward"]["max"] for row in updates if "episode_reward" in row]
    settings = json.loads((args.run / "case.json").read_text())
    report = {
        **settings, "case": args.run.name, "status": "passed" if passed else "incomplete_or_failed",
        "resume_from_update": args.start, "requested_end_update": args.end, "latest_checkpoint": latest,
        "train_exit": args.train_exit, "oom_detected_in_logs": oom, "gpu_peaks": peaks,
        "min_sampled_free_mib": min(free, default=None), "max_episode_reward": max(rewards, default=None),
        "metrics_error": metrics_error, "checkpoint_error": checkpoint_error, "adapter": adapter, "updates": updates,
    }
    path = args.attempt / "report.json"
    write_json(path, report)
    print(path)
    return 0 if passed else 1


def estimate(directory, updates, parallel_jobs, first_batch=False):
    reports = {}
    for path in sorted(directory.glob("*/report.json")):
        report = json.loads(path.read_text())
        reports[report["case"]] = report
    if not reports:
        raise ValueError(f"No training reports under {directory}")
    cases = FIRST_BATCH_CASES if first_batch else sorted(reports)
    estimates = []
    print("Case                        min/update  Train (h)  25% reserve included (h)")
    for case in cases:
        if case not in reports:
            print(f"{case:<27} no timing data")
            continue
        seconds = [row["seconds"] for row in reports[case]["updates"]]
        if not seconds or not all(math.isfinite(value) and value > 0 for value in seconds):
            raise ValueError(f"No valid update times for {case} under {directory}")
        mean = statistics.mean(seconds)
        hours = mean * updates / 3600
        estimates.append(hours)
        print(f"{case:<27} {mean / 60:>10.2f} {hours:>10.1f} {hours * 1.25:>25.1f}")
    if not estimates:
        raise ValueError(f"No matching training reports under {directory}")
    total_hours = sum(estimates)
    label = "Known cases in series" if len(estimates) < len(cases) else "All cases in series"
    print(f"{label:<27} {'':>10} {total_hours:>10.1f} {total_hours * 1.25:>25.1f}")
    if parallel_jobs > 1:
        jobs = min(parallel_jobs, len(estimates))
        loads = [0.0] * jobs
        for hours in sorted(estimates, reverse=True):
            slot = loads.index(min(loads))
            loads[slot] += hours
        elapsed = max(loads)
        print(f"{jobs} concurrent dual-GPU jobs: about {elapsed:.1f} h when balanced, {elapsed * 1.25:.1f} h with reserve.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    init = commands.add_parser("prepare")
    init.add_argument("run", type=Path)
    init.add_argument("attempt", type=Path)
    init.add_argument("environment", choices=("alfworld", "webshop"))
    init.add_argument("model", choices=("1.5b", "7b"))
    init.add_argument("method", choices=("grpo", "gigpo"))
    init.add_argument("seed", type=int)
    init.add_argument("phase", choices=("calibrate", "train", "eval"))
    report = commands.add_parser("summarize")
    report.add_argument("run", type=Path)
    report.add_argument("attempt", type=Path)
    report.add_argument("start", type=int)
    report.add_argument("end", type=int)
    report.add_argument("train_exit", type=int)
    timing = commands.add_parser("estimate")
    timing.add_argument("directory", type=Path, nargs="?", default=DEFAULT_REPORTS)
    timing.add_argument("--updates", type=int, default=150)
    timing.add_argument("--parallel-jobs", type=int, default=1)
    timing.add_argument("--first-batch", action="store_true")
    args = parser.parse_args()
    try:
        if args.action == "estimate":
            if args.updates < 1 or args.parallel_jobs < 1:
                parser.error("updates and parallel jobs must be positive")
            estimate(args.directory, args.updates, args.parallel_jobs, args.first_batch)
        elif args.action == "prepare":
            prepare(args)
        else:
            return summarize(args)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
