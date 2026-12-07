"""Record and summarize the evidence for a two-update Slurm smoke run."""

import argparse
import csv
import json
import math
import os
import re
import subprocess
from pathlib import Path

from experiment import sha256_file


def gpu_ids():
    import torch
    import flash_attn  # noqa: F401 - verify the import in the GPU environment
    import vllm  # noqa: F401

    if torch.cuda.device_count() != 2:
        raise RuntimeError(f"Exactly two visible CUDA devices are required, got {torch.cuda.device_count()}")
    query = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader,nounits",
    ], text=True)
    devices = [[item.strip() for item in row] for row in csv.reader(query.splitlines())]
    cuda_uuids = {str(getattr(torch.cuda.get_device_properties(i), "uuid", "")).lower().removeprefix("gpu-") for i in range(2)}
    selected = [row for row in devices if row[1].lower().removeprefix("gpu-") in cuda_uuids]
    if len(selected) != 2:
        allocation = set(os.environ.get("SLURM_JOB_GPUS", "").split(","))
        selected = [row for row in devices if row[0] in allocation or row[1] in allocation]
    if len(selected) != 2 and len(devices) == 2:
        selected = devices
    if len(selected) != 2:
        raise RuntimeError("Unable to map both visible CUDA devices to nvidia-smi UUIDs")
    print(",".join(row[1] for row in selected))


def adapter_info(run, step):
    path = run / "train" / "adapters" / f"global_step_{step}"
    weights = path / "adapter_model.safetensors"
    config = path / "adapter_config.json"
    info = {"saved": weights.is_file() and weights.stat().st_size > 0 and config.is_file()}
    if not info["saved"]:
        return info
    try:
        import torch
        from safetensors import safe_open

        settings = json.loads(config.read_text())
        with safe_open(weights, framework="pt", device="cpu") as tensors:
            keys = list(tensors.keys())
            valid = bool(keys) and all(torch.isfinite(tensors.get_tensor(key)).all().item() for key in keys)
        info.update({
            "finite": valid, "tensors": len(keys), "r": settings["r"],
            "alpha": settings["lora_alpha"], "sha256": sha256_file(weights),
        })
    except Exception as exc:
        info["error"] = str(exc)
    return info


def summarize(run, stage, train_exit, eval_exit):
    meta = json.loads((run / "case.json").read_text())
    metrics_path = run / "train-metrics.jsonl"
    updates = [json.loads(row) for row in metrics_path.read_text().splitlines()] if metrics_path.is_file() else []
    telemetry = run / "gpu-train.csv"
    peaks = {}
    if telemetry.is_file():
        for row in csv.reader(telemetry.read_text().splitlines()):
            if len(row) != 5 or not row[3].strip().isdigit():
                continue
            _, uuid, name, used, total = (value.strip() for value in row)
            peak = max(int(used), peaks.get(uuid, {}).get("peak_mib", 0))
            peaks[uuid] = {"name": name, "peak_mib": peak, "total_mib": int(total)}
    adapters = {str(step): adapter_info(run, step) for step in (1, 2)}
    summary_path = run / "dev" / "summary.json"
    dev = json.loads(summary_path.read_text()) if summary_path.is_file() else None
    log = "".join(
        path.read_text(errors="replace") for path in (run / "train" / "train.log", run / "eval.log") if path.is_file()
    )
    oom = bool(re.search(r"out of memory|OutOfMemoryError|CUDNN_STATUS_ALLOC_FAILED", log, flags=re.I))
    schedule = run / "train" / "schedule.json"
    ok = (
        train_exit == 0 and eval_exit == 0 and not oom
        and [row["update"] for row in updates] == [1, 2]
        and all(math.isfinite(row["seconds"]) and row["seconds"] > 0 for row in updates)
        and len(peaks) == 2
        and all(info.get("finite") and info.get("r") == 16 and info.get("alpha") == 16 for info in adapters.values())
        and dev is not None and dev["games"] > 0
    )
    report = {
        **meta, "status": "passed" if ok else "incomplete_or_failed", "last_stage": stage,
        "train_exit": train_exit, "eval_exit": eval_exit, "oom_detected_in_logs": oom,
        "schedule_sha256": sha256_file(schedule) if schedule.is_file() else None,
        "updates": updates, "gpu_peak_sample_interval_seconds": 1, "gpu_peaks": peaks,
        "adapters": adapters, "development": dev,
    }
    target = run / "report.json"
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(target)
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("gpu-ids")
    summary = commands.add_parser("summarize")
    summary.add_argument("run", type=Path)
    summary.add_argument("--stage", required=True)
    summary.add_argument("--train-exit", type=int)
    summary.add_argument("--eval-exit", type=int)
    matrix = commands.add_parser("matrix")
    matrix.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "gpu-ids":
        gpu_ids()
        return 0
    if args.action == "summarize":
        return summarize(args.run, args.stage, args.train_exit, args.eval_exit)

    reports = {}
    for path in sorted(args.directory.glob("*/report.json")):
        item = json.loads(path.read_text())
        reports[item["case"]] = item
    expected = [f"{env}-{size}-{method}" for env, size in (
        ("webshop", "1.5b"), ("webshop", "7b"), ("alfworld", "7b"),
    ) for method in ("grpo", "gigpo")]
    results = [reports.get(case, {"case": case, "status": "no_report"}) for case in expected]
    matched = {}
    for first, second in zip(expected[::2], expected[1::2], strict=True):
        a = reports.get(first, {}).get("schedule_sha256")
        b = reports.get(second, {}).get("schedule_sha256")
        matched[first.removesuffix("-grpo")] = bool(a and a == b)
    print(json.dumps({"cases": results, "matched_schedules": matched}, indent=2, ensure_ascii=False))
    return 0 if all(row["status"] == "passed" for row in results) and all(matched.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
