"""Unsafe, failed, or semantically different trials must not win calibration."""

import json
from pathlib import Path
import subprocess
import sys

import pytest


def write_case(root, micro, *, error=None, output="same response", peak=28000, gradient="0.500"):
    run = root / f"micro-{micro}"
    (run / "rollouts").mkdir(parents=True)
    (run / "exit_code.txt").write_text("137" if error else "0")
    log = "CUDA out of memory" if error else f"step:1 - actor/grad_norm:{gradient} - timing_s/update_actor:{10 if micro == 1 else 6} - timing_s/old_log_prob:1.000 - timing_s/ref:1.000 - perf/max_memory_allocated_gb:21.000 - perf/max_memory_reserved_gb:27.000"
    (run / "train.log").write_text(log + "\n")
    (run / "rollouts/1.jsonl").write_text(json.dumps({"input": "same prompt", "output": output}) + "\n")
    (run / "gpu-monitor.csv").write_text(f"timestamp, memory.used [MiB], memory.total [MiB], utilization.gpu [%]\nnow, {peak}, 32607, 50\n")


@pytest.mark.parametrize("case, expected", [("faster", 2), ("oom", 1), ("changed_output", 1), ("unsafe_memory", 1), ("nan_gradient", 1)])
def test_calibration_only_selects_safe_equivalent_trials(tmp_path, case, expected):
    write_case(tmp_path, 1)
    options = {"error": True} if case == "oom" else {"output": "different"} if case == "changed_output" else {"peak": 32000} if case == "unsafe_memory" else {"gradient": "nan"} if case == "nan_gradient" else {}
    write_case(tmp_path, 2, **options)
    repo = Path(__file__).resolve().parents[2]
    result = subprocess.run([sys.executable, "-m", "examples.gigpo_trainer.summarize_gpu_calibration", str(tmp_path)], cwd=repo, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads((tmp_path / "summary.json").read_text())["recommended_ppo_micro_batch_size"] == expected
