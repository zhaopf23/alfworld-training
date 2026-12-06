"""Increasing environment concurrency must not leave unreachable training steps."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq


REPO = Path(__file__).resolve().parents[2]


def invoke(**settings):
    env = {key: value for key, value in os.environ.items() if not key.startswith(("PILOT_", "TRAIN_DATA_", "GROUP_SIZE", "SKIP_DATA_PREPARE", "DATA_ROOT"))}
    env.update({key: str(value) for key, value in settings.items()}, PILOT_DRY_RUN="1")
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    return subprocess.run(["bash", "examples/gigpo_trainer/run_alfworld_pilot.sh"], cwd=REPO, env=env, capture_output=True, text=True)


def test_default_and_higher_concurrency_derive_reachable_training_counts():
    default = invoke()
    assert default.returncode == 0
    assert json.loads(default.stdout)["training_steps"] == 8
    packed = invoke(PILOT_BATCH_TASKS=8)
    assert packed.returncode == 0
    info = json.loads(packed.stdout)
    assert info["training_steps"] == 2
    assert info["trajectories_per_batch"] == 16


def test_unreachable_explicit_step_count_is_rejected():
    result = invoke(PILOT_BATCH_TASKS=8, PILOT_STEPS=8)
    assert result.returncode != 0
    assert "increase PILOT_EPOCHS" in result.stderr


def test_cached_parquet_size_controls_available_batches(tmp_path):
    (tmp_path / "text").mkdir()
    pq.write_table(pa.table({"slot": list(range(12))}), tmp_path / "text/train.parquet")
    result = invoke(SKIP_DATA_PREPARE=1, DATA_ROOT=tmp_path, TRAIN_DATA_SIZE=32, PILOT_BATCH_TASKS=4)
    assert result.returncode == 0, result.stderr
    info = json.loads(result.stdout)
    assert info["train_rows"] == 12
    assert info["training_steps"] == 3
