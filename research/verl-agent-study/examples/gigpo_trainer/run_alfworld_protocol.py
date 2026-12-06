"""Run the paired GPU study on the existing AutoDL installation and persistent file storage."""

import argparse
import csv
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from agent_system.environments.env_package.alfworld.replay_data import file_sha256, write_json
from examples.gigpo_trainer.alfworld_protocol_report import audit_training, compare, read

GIB = 1024**3
SOURCE_SHA = "c2eb7644101783e74848cb877b4ea99272f6eeb655c99b94fef9a42fd726d23d"
ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = Path("./work/archive")
SOURCE = ROOT / "runs/alfworld-grpo-followup-20261125-210851/checkpoints/global_step_12"


@contextmanager
def monitor(output):
    fields = "timestamp,name,memory.used,memory.total,utilization.gpu,power.draw"
    with (output / "gpu.csv").open("w") as log:
        process = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=" + fields, "--format=csv", "-l", "5"],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            yield
        finally:
            process.terminate()
            process.wait(timeout=10)


def checkpoint(path, original=False):
    adapter = path / "actor/lora_adapter"
    files = [path / "data.pt", adapter / "adapter_config.json", adapter / "adapter_model.safetensors"]
    files += [path / "actor" / f"{name}_world_size_1_rank_0.pt" for name in ("model", "optim", "extra_state")]
    if not all(p.is_file() and p.stat().st_size for p in files):
        raise ValueError(f"Incomplete single-card checkpoint at {path}")
    if original and (path.name != "global_step_12" or file_sha256(files[2]) != SOURCE_SHA):
        raise ValueError("The starting adapter differs from the archived step 12")
    return files


def train_command(arm, source, end, schedule, output):
    first = int(source.name.removeprefix("global_step_")) + 1
    if (first, end) not in ((13, 20), (21, 24), (21, 28)) or arm not in ("A", "B"):
        raise ValueError("Unexpected training branch or checkpoint interval")
    updates = dict(
        OUTPUT_DIR=str(output),
        TRAIN_DATA_SIZE="16",
        VAL_DATA_SIZE="16",
        PILOT_BATCH_TASKS="2",
        GROUP_SIZE="4",
        PILOT_EPOCHS=str(max(3, (end + 7) // 8)),
        PILOT_STEPS=str(end),
        MAX_RESPONSE_LENGTH="256",
        SKIP_DATA_PREPARE="1",
    )
    args = [
        "bash",
        "examples/gigpo_trainer/run_alfworld_pilot.sh",
        "algorithm.adv_estimator=grpo",
        "trainer.resume_mode=resume_path",
        f"trainer.resume_from_path={source}",
        f"++env.alfworld.training_manifest={schedule}",
        f"++env.alfworld.first_iteration={first}",
        f"++env.alfworld.pickup_bonus={int(arm == 'B')}",
        f"env.alfworld.trace_dir={output / 'traces'}",
        "trainer.val_before_train=False",
        "trainer.test_freq=-1",
        f"trainer.save_freq={end}",
        "trainer.max_actor_ckpt_to_keep=1",
        "actor_rollout_ref.model.init_seed=0",
        "actor_rollout_ref.rollout.micro_batch_size=8",
        f"trainer.experiment_name=alfworld_pickup_{arm}_{end}",
    ]
    return args, updates


class Study:
    def __init__(self, args, deadline):
        self.args, self.deadline = args, deadline
        self.output = args.output.resolve()
        self.output.mkdir(parents=True, exist_ok=False)
        self.env = dict(
            os.environ,
            PYTHONPATH=str(ROOT) + os.pathsep + os.getenv("PYTHONPATH", ""),
            PYTHONHASHSEED="0",
            PYTHONUNBUFFERED="1",
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            WANDB_MODE="disabled",
            MODEL_PATH=str(args.model),
            DATA_ROOT=str(args.parquet),
            ALFWORLD_DATA=str(args.data),
        )
        self.stages = {}
        self.schedule = read(args.schedule)

    def remaining(self):
        return self.deadline - time.time()

    def run(self, name, command, seconds, updates=None):
        seconds = min(seconds, self.remaining() - self.args.reserve * 60)
        if seconds < 1:
            raise TimeoutError("Reached the reserved archiving window")
        until = time.monotonic() + seconds
        with (self.output / (name + ".log")).open("w") as log:
            print(name, "budget seconds", round(seconds), flush=True)
            t = time.monotonic()
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env={**self.env, **(updates or {})},
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                while process.poll() is None:
                    if time.monotonic() >= until:
                        raise TimeoutError(name)
                    free = [
                        shutil.disk_usage(d).free for d in (self.output, Path("./work"), Path("/"))
                    ]
                    with (self.output / "disk.csv").open("a") as metrics:
                        csv.writer(metrics).writerow([int(time.time()), name, *free])
                    if min(free) < GIB:
                        raise OSError("Output filesystem has under 1 GiB free")
                    time.sleep(min(5, max(0.1, until - time.monotonic())))
                if process.returncode:
                    raise subprocess.CalledProcessError(process.returncode, command)
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                self.stages[name] = {"seconds": round(time.monotonic() - t, 2), "exit": process.returncode}
                write_json(self.output / "timing.json", self.stages)

    def evaluate(self, label, source, phase, minutes):
        a = self.args
        cmd = [
            sys.executable,
            "-m",
            "examples.gigpo_trainer.alfworld_protocol_eval",
            phase,
            "--cases",
            a.cases,
            "--schedule",
            a.schedule,
            "--corpus",
            ROOT,
            "--model",
            a.model,
            "--data",
            a.data,
            "--adapter",
            source / "actor/lora_adapter",
            "--output",
            self.output / label,
        ]
        self.run(label + "-" + phase, cmd, minutes * 60)
        summary = read(self.output / label / phase / "summary.json")
        required = {"facts": 12, "qa": 12, "retrieval": 6, "historical": 16, "development": 12}
        if summary["cases"] != required[phase]:
            raise ValueError("Incomplete evaluation")

    def train(self, arm, source, end, evaluation_seconds=40 * 60):
        first = int(source.name.removeprefix("global_step_")) + 1
        name = f"{arm}{end}"
        dest = self.output / name
        command, updates = train_command(arm, source, end, self.args.schedule, dest)
        self.run(
            "train-" + name, command, self.remaining() - self.args.reserve * 60 - evaluation_seconds, updates
        )
        path = dest / "checkpoints" / f"global_step_{end}"
        files = checkpoint(path)
        if file_sha256(path / "actor/lora_adapter/adapter_model.safetensors") == file_sha256(
            source / "actor/lora_adapter/adapter_model.safetensors"
        ):
            raise ValueError("Adapter weights did not change")
        write_json(dest / "checkpoint-sha256.json", {str(p.relative_to(path)): file_sha256(p) for p in files})
        write_json(
            dest / "training-audit.json", audit_training(dest, first, end, int(arm == "B"), self.schedule)
        )
        return path

    def execute(self):
        a = self.args
        files = checkpoint(a.source, True)
        size = sum(p.stat().st_size for p in files)

        def space_for_pair():
            return shutil.disk_usage(self.output).free >= int(2.2 * size) + 2 * GIB

        if not space_for_pair():
            raise OSError("Persistent output needs room for both complete checkpoints and logs")
        for p in (a.cases, a.schedule):
            shutil.copyfile(p, self.output / p.name)
        self.run(
            "prepare",
            [
                sys.executable,
                "-m",
                "examples.gigpo_trainer.prepare_alfworld_pilot_data",
                "--data-root",
                a.parquet,
            ],
            180,
        )
        self.evaluate("step12", a.source, "development", 25)
        self.evaluate("step12", a.source, "facts" if a.extended else "qa", 35 if a.extended else 8)
        dev_time = self.stages["step12-development"]["seconds"]
        eval_seconds = max(40 * 60, dev_time * (56 / 12) * 1.15 + 4 * 60)
        ends = {arm: self.train(arm, a.source, 20, eval_seconds) for arm in ("A", "B")}
        end = 20
        seconds20 = sum(self.stages[f"train-{arm}20"]["seconds"] for arm in ends)
        predicted_extension = seconds20 / 2 * 1.15
        if (
            a.extended
            and space_for_pair()
            and self.remaining() > a.reserve * 60 + eval_seconds + predicted_extension
        ):
            # Keep both step 20 copies. An interrupted extension can still be compared at step 20.
            extension = {}
            for arm, source in ends.items():
                try:
                    extension[arm] = self.train(arm, source, 24, eval_seconds)
                except (TimeoutError, OSError, subprocess.CalledProcessError, ValueError) as error:
                    write_json(self.output / "extension-incomplete.json", {"arm": arm, "error": repr(error)})
                    break
            if len(extension) == 2:
                ends, end = extension, 24
        for phase in ("development", "historical", "qa"):
            for arm, source in ends.items():
                self.evaluate(f"{arm}{end}", source, phase, 25 if phase != "qa" else 8)
        historical = {e["game_id"]: e for e in read(ROOT / read(a.cases)["retrieval_trace"])["episodes"]}
        write_json(
            self.output / "paired-results.json", {"step": end, **compare(self.output, end, historical)}
        )
        if not a.extended:
            if self.remaining() > (a.reserve + 5) * 60:
                try:
                    self.evaluate("step12", a.source, "facts", min(12, self.remaining() / 60 - a.reserve))
                except TimeoutError:
                    print(
                        "Factual pairs completed within the optional 12-minute window are retained",
                        flush=True,
                    )
            return
        if self.remaining() > (a.reserve + 15) * 60:
            try:
                self.evaluate("step12", a.source, "retrieval", min(30, (self.remaining() / 60 - a.reserve)))
            except TimeoutError:
                print("Retrieval timed out; completed pairs are retained", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, default=ROOT / "protocol-data/cases.json")
    p.add_argument("--schedule", type=Path, default=ROOT / "protocol-data/schedule.json")
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--model", type=Path, default=Path("./work/models/Qwen2.5-1.5B-Instruct"))
    p.add_argument("--parquet", type=Path, default=Path("./work/data/alfworld-pilot-16"))
    p.add_argument("--data", type=Path, default=os.getenv("ALFWORLD_DATA"))
    p.add_argument(
        "--output", type=Path, required=True, help="New directory on persistent AutoDL file storage"
    )
    p.add_argument(
        "--deadline-epoch", type=int, help="Absolute rental cutoff, capped at five hours from container start"
    )
    p.add_argument(
        "--poweroff", action="store_true", help="Shut down the AutoDL instance at completion or failure"
    )
    p.add_argument(
        "--extended",
        action="store_true",
        help="Opt in to five hours, the step 24 extension and retrieval diagnostics. Default: step 20 and 210 minutes.",
    )
    a = p.parse_args()
    mountinfo = Path("/proc/self/mountinfo")
    mounted = mountinfo.exists() and any(
        line.split()[4] == str(ARCHIVE.resolve()) for line in mountinfo.read_text().splitlines()
    )
    if not (
        platform.system() == "Linux"
        and Path("./work/agent-env.sh").is_file()
        and mounted
        and a.output.resolve().is_relative_to(ARCHIVE.resolve())
        and a.output.resolve() != ARCHIVE.resolve()
    ):
        p.error("Use the prepared AutoDL instance and a new output directory on its mounted file storage")
    import psutil

    budget_seconds = (300 if a.extended else 210) * 60
    deadline = min(
        a.deadline_epoch or float("inf"),
        psutil.Process(1).create_time() + budget_seconds,
        time.time() + budget_seconds,
    )
    a.reserve = 20
    a.source = a.source.resolve()
    shutdown = shutil.which("shutdown")
    if a.poweroff and not shutdown:
        p.error("AutoDL shutdown command is missing")
    if a.poweroff:
        # Detached deadline also covers blocked disk IO or an interrupted supervising SSH session.
        subprocess.Popen(
            [
                "bash",
                "-c",
                'sleep "$1"; exec "$2" -h now',
                "watchdog",
                str(max(0, int(deadline - time.time()) - 30)),
                shutdown,
            ],
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    study = None
    try:
        if deadline - time.time() <= a.reserve * 60:
            raise TimeoutError("Insufficient remaining rental time")
        import torch

        if not torch.cuda.is_available() or not a.data:
            raise RuntimeError("Activate the training environment and set ALFWORLD_DATA on a CUDA instance")
        study = Study(a, deadline)
        write_json(
            study.output / "settings.json",
            dict(
                deadline_epoch=deadline,
                budget_minutes=budget_seconds // 60,
                extended=a.extended,
                source=str(a.source),
                source_adapter_sha256=SOURCE_SHA,
                model=str(a.model),
                gpu=torch.cuda.get_device_name(),
                free_bytes=shutil.disk_usage(study.output).free,
            ),
        )
        with monitor(study.output):
            study.execute()
        write_json(study.output / "completion.json", {"completed": True, "time": time.time()})
    except BaseException as error:
        if study:
            write_json(
                study.output / "completion.json",
                {"completed": False, "error": repr(error), "time": time.time()},
            )
        raise
    finally:
        if a.poweroff:
            subprocess.run([shutdown, "-h", "now"], check=True)


if __name__ == "__main__":
    main()
