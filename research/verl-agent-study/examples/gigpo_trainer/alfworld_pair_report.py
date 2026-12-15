"""Check that GRPO and GiGPO saw the same games and report paired validation outcomes."""

import argparse
import json
from pathlib import Path


def read_batches(directory, phase, required_batches):
    paths = sorted(directory.glob(f"{phase}-*.json"))
    batches = [json.loads(path.read_text()) for path in paths]
    if len(batches) != required_batches:
        raise ValueError(f"{directory}: expected {required_batches} {phase} batches, found {len(batches)}")
    for index, batch in enumerate(batches, start=1):
        if batch["version"] != 1 or batch["phase"] != phase or batch["batch"] != index:
            raise ValueError(f"{directory}: unexpected trace batch {batch['batch']}")
        if not batch["episodes"] or any(not episode["end"] or not episode["steps"] for episode in batch["episodes"]):
            raise ValueError(f"{directory}: {phase} batch {index} is incomplete")
    return batches


def signatures(batch):
    return [
        (episode["game_id"], episode["game_sha256"], episode["group"], episode["replicate"],
         episode["env_seed"], episode["initial"])
        for episode in batch["episodes"]
    ]


def won(episode):
    return episode["steps"][-1]["after"]["won"]


def summarize_training(batches):
    return [
        {
            "batch": batch["batch"],
            "successes": sum(won(episode) for episode in batch["episodes"]),
            "trajectories": len(batch["episodes"]),
            "environment_steps": sum(len(episode["steps"]) for episode in batch["episodes"]),
            "group_games": [episode["game_id"] for episode in batch["episodes"] if episode["replicate"] == 0],
        }
        for batch in batches
    ]


def compare(root, steps, batch_tasks, group_size, validation_tasks):
    folders = {method: root / method / "traces" for method in ("grpo", "gigpo")}
    train = {method: read_batches(directory, "train", steps) for method, directory in folders.items()}
    for index, (grpo, gigpo) in enumerate(zip(train["grpo"], train["gigpo"], strict=True), start=1):
        group_signatures = signatures(grpo)
        if len(group_signatures) != batch_tasks * group_size:
            raise ValueError(f"Wrong training budget in batch {index}")
        if group_signatures != signatures(gigpo) or grpo["max_steps"] != gigpo["max_steps"]:
            raise ValueError(f"Training task, initial state, or horizon mismatch in batch {index}")
        for group_index in range(batch_tasks):
            group = group_signatures[group_index * group_size:(group_index + 1) * group_size]
            expected = [(group[0][0], group[0][1], group_index, i, group[0][4], group[0][5])
                        for i in range(group_size)]
            if group != expected:
                raise ValueError(f"Inconsistent same-task group in batch {index}, group {group_index}")

    validation = {method: read_batches(directory, "validation", 2) for method, directory in folders.items()}
    fixed = signatures(validation["grpo"][0])
    if len(fixed) != validation_tasks or len({row[0] for row in fixed}) != validation_tasks:
        raise ValueError("Expected a fixed validation set with distinct games")
    if any(signatures(batch) != fixed for batches in validation.values() for batch in batches):
        raise ValueError("Validation games or initial states differ across runs")
    if any(batch["max_steps"] != validation["grpo"][0]["max_steps"]
           for batches in validation.values() for batch in batches):
        raise ValueError("Validation horizons differ across runs")
    return {
        "training": {method: summarize_training(batches) for method, batches in train.items()},
        "validation_totals": {
            method: {"before": sum(map(won, batches[0]["episodes"])),
                     "after": sum(map(won, batches[1]["episodes"])), "tasks": validation_tasks}
            for method, batches in validation.items()
        },
        "validation_tasks": [
            {"game_id": game[0], **{
                f"{method}_{phase}": won(validation[method][index]["episodes"][slot])
                for method in folders for index, phase in enumerate(("before", "after"))
            }}
            for slot, game in enumerate(fixed)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--batch-tasks", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--validation-tasks", type=int, default=16)
    args = parser.parse_args()
    report = compare(args.root, args.steps, args.batch_tasks, args.group_size, args.validation_tasks)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
