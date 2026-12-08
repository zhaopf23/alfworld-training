"""Evaluate archived training milestones on one fixed development set."""

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

from experiment import ROOT, sha256_file
from long_run import checkpoint_step

CURVE_COLUMNS = (
    "environment", "model", "method", "seed", "step", "games", "won", "success_rate",
    "mean_task_score", "training_schedule_sha256", "development_manifest_sha256",
    "base_sha256", "adapter_sha256",
)


def milestones(target):
    if target < 1:
        raise ValueError("The training target must be positive")
    return sorted({0, min(10, target), *range(25, target, 25), target})


def evaluation_output(run, step, target):
    if step == target:
        return run / "dev"
    return run / "dev-progress" / f"global_step_{step}"


def adapter_path(run, step):
    return run / "train" / "adapters" / f"global_step_{step}"


def read_curve(run, case, target):
    rows = []
    evaluation_signature = None
    case_count = None
    limit = int(case["configuration"]["LONG_EVAL_CASES"])
    for step in milestones(target):
        output = evaluation_output(run, step, target)
        summary_file = output / "summary.json"
        if not summary_file.is_file():
            continue
        settings = json.loads((output / "settings.json").read_text())
        summary = json.loads(summary_file.read_text())
        adapter_sha = sha256_file(adapter_path(run, step) / "adapter_model.safetensors") if step else None
        if (
            settings["manifest_sha256"] != case["development_manifest_sha256"]
            or settings["limit"] != limit or settings["adapter_sha256"] != adapter_sha
            or not settings["base_sha256"]
        ):
            raise ValueError(f"Evaluation inputs differ at update {step} in {run}")
        signature = {key: value for key, value in settings.items() if key != "adapter_sha256"}
        games, won = summary["games"], summary["won"]
        mean_score = summary.get("mean_task_score")
        if case["environment"] == "webshop" and mean_score is None:
            raise ValueError(f"Missing WebShop mean task score at update {step} in {run}")
        if not 0 < games <= limit or not 0 <= won <= games or (mean_score is not None and not math.isfinite(mean_score)):
            raise ValueError(f"Invalid evaluation scores at update {step} in {run}")
        if evaluation_signature is None:
            evaluation_signature, case_count = signature, games
        if signature != evaluation_signature or games != case_count:
            raise ValueError(f"Evaluation settings or case count changed at update {step} in {run}")
        rows.append({
            **{key: case[key] for key in (
                "environment", "model", "method", "seed", "development_manifest_sha256",
            )},
            "step": step, "games": games, "won": won, "success_rate": f"{won / games:.6f}",
            "mean_task_score": mean_score, "training_schedule_sha256": case["schedule_sha256"],
            "base_sha256": settings["base_sha256"], "adapter_sha256": adapter_sha,
        })
    return rows


def write_curve(rows, stream):
    writer = csv.DictWriter(stream, fieldnames=CURVE_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def update_curve(run, case, target):
    rows = read_curve(run, case, target)
    destination = run / "learning-curve.csv"
    pending = destination.with_suffix(".tmp")
    with pending.open("w", newline="") as stream:
        write_curve(rows, stream)
    pending.replace(destination)
    return {row["step"] for row in rows}


def evaluate(run, max_points):
    case = json.loads((run / "case.json").read_text())
    target = int(case["configuration"]["UPDATES"])
    trained = checkpoint_step(run, target)
    expected = milestones(target)
    finished = update_curve(run, case, target)
    available = [step for step in expected if step <= trained and step not in finished]
    for step in available[:max_points]:
        command = [
            sys.executable, "-u", str(ROOT / "tools/long_eval.py"), "run", "dev",
            "--env", case["environment"], "--model-size", case["model"], "--model-path", case["model_path"],
            "--output", str(evaluation_output(run, step, target)),
            "--limit", case["configuration"]["LONG_EVAL_CASES"], "--batch", "1",
        ]
        if step:
            adapter = adapter_path(run, step)
            if not (adapter / "adapter_model.safetensors").is_file():
                raise ValueError(f"Missing archived LoRA for update {step}: {adapter}")
            command.extend(["--adapter", str(adapter)])
        print(f"Evaluating update {step} for {run.name}", flush=True)
        subprocess.run(command, check=True)
        finished = update_curve(run, case, target)
    print(json.dumps({
        "trained_through": trained, "evaluated_steps": sorted(finished),
        "ready_to_evaluate": [step for step in expected if step <= trained and step not in finished],
        "waiting_for_training": [step for step in expected if step > trained],
        "curve": str(run / "learning-curve.csv"),
    }, ensure_ascii=False))


def collect(directory):
    paths = sorted(directory.glob("*/learning-curve.csv"))
    if not paths:
        raise ValueError(f"No learning curves under {directory}")
    rows = []
    for path in paths:
        with path.open(newline="") as stream:
            rows.extend(csv.DictReader(stream))
    rows.sort(key=lambda row: (row["environment"], row["model"], int(row["seed"]), int(row["step"]), row["method"]))
    write_curve(rows, sys.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    plan = commands.add_parser("milestones")
    plan.add_argument("target", type=int)
    run = commands.add_parser("evaluate")
    run.add_argument("run", type=Path)
    run.add_argument("--max-points", type=int, default=2)
    join = commands.add_parser("collect")
    join.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "milestones":
            print("evaluation_steps=" + ",".join(map(str, milestones(args.target))))
        elif args.action == "evaluate":
            if args.max_points < 1:
                parser.error("--max-points must be positive")
            evaluate(args.run, args.max_points)
        else:
            collect(args.directory)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")
    except subprocess.CalledProcessError as exc:
        parser.exit(1, f"Evaluation exited with status {exc.returncode}\n")


if __name__ == "__main__":
    main()
