"""Matched turn-credit training from the archived step-12 actor on one AutoDL GPU."""

import argparse
import os
import random
import shutil
import subprocess
import time
from pathlib import Path

import psutil

from agent_system.environments.env_package.alfworld.replay_data import file_sha256, write_json
from examples.gigpo_trainer.alfworld_protocol_report import read, stages
from examples.gigpo_trainer.run_alfworld_protocol import (
    ARCHIVE,
    ROOT,
    SOURCE,
    Study,
    checkpoint,
    monitor,
    train_command,
)


def audit_segment(directory, mode, schedule, first, end):
    results = []
    games = {r["iteration"]: r["games"] for r in schedule["training_schedule"]}
    for number in range(first, end + 1):
        episodes = read(directory / "traces" / f"train-{number - first + 1:04d}.json")["episodes"]
        rows = read(directory / "traces" / f"actor-input-{number:04d}.json")
        assert len(episodes) == 8 and len(rows) == sum(len(e["steps"]) for e in episodes)
        for slot, episode in enumerate(episodes):
            assert episode["game_id"] == games[number][slot // 4]["game_id"]
            actor = sorted((r for r in rows if r["slot"] == slot), key=lambda r: r["turn"])
            metrics = stages(episode)
            hit = metrics["first_pickup_step"]
            target = hit
            if hit is not None and mode == "placebo":
                target = random.Random(actor[0]["trajectory"]).randrange(len(actor)) + 1
            assert [r["turn"] for r in actor] == list(range(1, len(episode["steps"]) + 1))
            for r in actor:
                expected = float(target == r["turn"])
                assert r["turn_bonus"] == expected and r["environment_return"] == 10 * metrics["won"]
                assert abs(r["score"] - (r["environment_return"] + expected - 0.1 * (not r["valid"]))) < 1e-5
            results.append(dict(iteration=number, slot=slot, pickup=hit, credited=target, won=metrics["won"]))
    write_json(directory / "turn-audit.json", results)


def experiment(args, deadline):
    study = Study(args, deadline)
    args.reserve = 15
    checkpoint(args.source, original=True)
    if shutil.disk_usage(args.output).free < 36 * 2**30:
        raise OSError("Four archived checkpoints and logs require approximately 36 GiB on file storage")
    shutil.copyfile(args.schedule, args.output / "training-schedule.json")
    sources = {mode: args.source for mode in ("placebo", "event")}
    with monitor(args.output):
        for end in (20, 28):
            first = end - 7
            if end == 28:
                measured = sum(study.stages[f"{mode}20-train"]["seconds"] for mode in sources)
                if study.remaining() < measured * 1.12 + 35 * 60:
                    write_json(args.output / "budget-stop.json", {"completed_matched_step": 20})
                    break
            for mode in sources:
                label = f"{mode}{end}"
                dest = args.output / label
                command, env = train_command("A", sources[mode], end, args.schedule, dest)
                command += [f"++env.alfworld.turn_credit={mode}", f"trainer.experiment_name=credit_{label}"]
                study.run(label + "-train", command, study.remaining() - 30 * 60, env)
                new = dest / "checkpoints" / f"global_step_{end}"
                checkpoint(new)
                if file_sha256(new / "actor/lora_adapter/adapter_model.safetensors") == file_sha256(
                    sources[mode] / "actor/lora_adapter/adapter_model.safetensors"
                ):
                    raise ValueError("No adapter update")
                audit_segment(dest, mode, study.schedule, first, end)
                sources[mode] = new
            for mode, source in sources.items():
                for phase in ("development", "historical"):
                    study.evaluate(f"{mode}{end}", source, phase, 18)
    scores = {}
    for summary in args.output.glob("*/*/summary.json"):
        scores[str(summary.parent.relative_to(args.output))] = read(summary)
    write_json(args.output / "evaluation-summary.json", scores)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--schedule", type=Path, default=ROOT / "runs/alfworld-long-credit-prep/schedule.json")
    cli.add_argument("--cases", type=Path, default=ROOT / "protocol-data/cases.json")
    cli.add_argument("--source", type=Path, default=SOURCE)
    cli.add_argument("--model", type=Path, default=Path("./work/models/Qwen2.5-1.5B-Instruct"))
    cli.add_argument("--parquet", type=Path, default=Path("./work/data/alfworld-pilot-16"))
    cli.add_argument("--data", type=Path, default=os.environ.get("ALFWORLD_DATA"))
    cli.add_argument("--budget-minutes", type=int, default=300, help="Total rental time since container boot, up to 300 minutes")
    args = cli.parse_args()
    if not 1 <= args.budget_minutes <= 300:
        cli.error("budget-minutes must be between 1 and 300")
    if (
        not args.data
        or not Path("./work/agent-env.sh").is_file()
        or not args.output.resolve().is_relative_to(ARCHIVE.resolve())
    ):
        cli.error("Use the prepared AutoDL instance with persistent output")
    if args.output.exists() or args.output.resolve() == ARCHIVE.resolve():
        cli.error("Select a new output folder")
    deadline = min(time.time(), psutil.Process(1).create_time()) + args.budget_minutes * 60
    shutdown = shutil.which("shutdown")
    if shutdown is None:
        cli.error("AutoDL shutdown command unavailable")
    subprocess.Popen(
        [
            "bash",
            "-c",
            'sleep "$1"; exec "$2" -h now',
            "cutoff",
            str(max(0, int(deadline - time.time()) - 30)),
            shutdown,
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        experiment(args, deadline)
    finally:
        os.sync()
        # AutoDL may provide shutdown as a shell file without a shebang.
        subprocess.run(["bash", "-c", 'exec "$@"', "poweroff", shutdown, "-h", "now"], check=True)
