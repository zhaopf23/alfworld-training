"""Analyze available run artifacts without assuming that planned batches finished."""

import argparse
import json
from pathlib import Path
import re
import runpy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run
    metrics = json.loads((run / "metrics.json").read_text())
    config = json.loads((run / "configuration.json").read_text())
    training = [row for row in metrics if row["step"] > 0]
    total_seconds = sum(row["timing_s/step"] for row in training)
    timings = {key: {"seconds": sum(row.get(key, 0) for row in training), "percent": 100 * sum(row.get(key, 0) for row in training) / total_seconds if total_seconds else 0} for key in ["timing_s/gen", "timing_s/update_actor", "timing_s/old_log_prob", "timing_s/ref", "timing_s/save_checkpoint"]}
    group = config.get("group_size", 2)
    tasks = config.get("train_batch_tasks", 2)
    count_per_batch = group * tasks
    projection = runpy.run_path(str(Path(__file__).resolve().parents[2] / "agent_system/environments/env_package/alfworld/projection.py"))["alfworld_projection"]
    action_audit = []
    for path in sorted((run / "rollouts").glob("*.jsonl"), key=lambda p: int(p.stem)):
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        formatted = matched = 0
        for row in records:
            match = re.search(r"Your admissible actions of the current situation are: \[(.*?)\]\.\s*\n\nNow", row["input"], re.S)
            if not match:
                raise ValueError("Could not locate the candidate-action region")
            candidates = re.findall(r"'([^']+)'", match.group(1))
            action, valid = projection([row["output"]], [candidates])
            formatted += valid[0]
            matched += int(action[0] in candidates)
        if records:
            action_audit.append({"training_batch": int(path.stem), "saved_interaction_rows": len(records), "format_compliance_rate": formatted / len(records), "strict_candidate_action_match_rate": matched / len(records)})
    validation_count = config.get("validation_tasks", 16)
    initial = next((row for row in metrics if row["step"] == 0 and "val/success_rate" in row), None)
    verification = json.loads((run / "verification.json").read_text()) if (run / "verification.json").exists() else {}
    report = {
        "scope": "Only the metrics and rollout files currently present locally; planned steps do not prove completion.",
        "verified_local_training_batches": [row["step"] for row in training],
        "locally_recorded_training_trajectories": len(training) * count_per_batch,
        "training_success_count_from_episode_metrics": sum(round(row["episode/success_rate"] * count_per_batch) for row in training),
        "initial_fixed_validation_success_count": round(initial["val/success_rate"] * validation_count) if initial else None,
        "fixed_validation_tasks": validation_count,
        "final_validation_verified": bool(verification.get("paired_validation_completed")),
        "timings": timings,
        "peak_allocated_gib": max((row["perf/max_memory_allocated_gb"] for row in training), default=None),
        "peak_reserved_gib": max((row["perf/max_memory_reserved_gb"] for row in training), default=None),
        "mean_prompt_tokens_by_batch": [row["prompt_length/mean"] for row in training],
        "padded_prompt_width": config.get("max_prompt_tokens", 2048),
        "action_audit": action_audit,
        "score_warning": "The rollout score is an episode outcome assigned to individual steps. Counting positive rows does not count successful tasks.",
    }
    (run / "local-analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
