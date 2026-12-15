"""Summarize actual PPO microbatch calibration without treating OOM as success."""

import hashlib
import csv
import json
import math
from pathlib import Path
import re
import sys


def main():
    root = Path(sys.argv[1])
    results = []
    reference_hash = None
    for run in sorted(root.glob("micro-*"), key=lambda p: int(p.name.split("-")[-1])):
        code = int((run / "exit_code.txt").read_text())
        log = (run / "train.log").read_text(errors="replace") if (run / "train.log").exists() else ""
        records = [line for line in log.splitlines() if re.search(r"\bstep:1 - ", line)]
        row = {"micro_batch_size": int(run.name.split("-")[-1]), "exit_code": code}
        if code == 0 and records:
            metrics = {key: float(value) for key, value in re.findall(r"([A-Za-z][\w/]*):(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", records[-1])}
            if "actor/grad_norm" not in metrics:
                row["error"] = "missing_or_nonfinite_gradient_norm"
                results.append(row)
                continue
            row.update({key: metrics[key] for key in ["timing_s/update_actor", "timing_s/old_log_prob", "timing_s/ref", "perf/max_memory_allocated_gb", "perf/max_memory_reserved_gb"]})
            row["actor/grad_norm"] = metrics["actor/grad_norm"]
            if not all(math.isfinite(value) for value in row.values()):
                row["error"] = "nonfinite_metrics"
                results.append(row)
                continue
            rollout = run / "rollouts/1.jsonl"
            outputs = [(r["input"], r["output"]) for r in (json.loads(line) for line in rollout.read_text().splitlines())]
            fingerprint = hashlib.sha256(json.dumps(outputs).encode()).hexdigest()
            if row["micro_batch_size"] == 1:
                reference_hash = fingerprint
            row["rollout_matches_micro_1"] = reference_hash is not None and fingerprint == reference_hash
            row["rollout_sha256"] = fingerprint
            monitor = run / "gpu-monitor.csv"
            if monitor.exists():
                samples = [{k.strip(): v.strip() for k, v in sample.items()} for sample in csv.DictReader(monitor.open())]
                if samples:
                    row["gpu_total_memory_mib"] = float(samples[0]["memory.total [MiB]"])
                    row["observed_peak_device_memory_mib"] = max(float(s["memory.used [MiB]"]) for s in samples)
                    row["memory_headroom_ok"] = metrics["perf/max_memory_allocated_gb"] * 1024 <= 0.9 * row["gpu_total_memory_mib"] and metrics["perf/max_memory_reserved_gb"] * 1024 <= 0.95 * row["gpu_total_memory_mib"] and row["observed_peak_device_memory_mib"] <= 0.95 * row["gpu_total_memory_mib"]
        else:
            row["error"] = "out_of_memory" if "out of memory" in log.lower() else "incomplete_or_failed"
        results.append(row)
    valid = [r for r in results if r.get("rollout_matches_micro_1") and r.get("memory_headroom_ok") and not r.get("error")]
    cost = lambda r: sum(r[k] for k in ["timing_s/update_actor", "timing_s/old_log_prob", "timing_s/ref"])
    best = min(valid, key=cost) if valid else None
    baseline = next((r for r in valid if r["micro_batch_size"] == 1), None)
    if best and baseline and cost(best) > 0.95 * cost(baseline):
        best = baseline
    report = {
        "scope": "Real PPO forward/backward, LR=0, greedy 8-step tasks. Recheck memory on longer prompts before applying a larger microbatch.",
        "recommendation_guard": "Finite gradients, identical rollout text, >=10% allocated and >=5% reserved/device memory headroom; require >=5% timed improvement over micro-1 before increasing the batch",
        "recommended_ppo_micro_batch_size": best["micro_batch_size"] if best else None,
        "results": results,
    }
    (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
