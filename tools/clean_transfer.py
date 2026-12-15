"""Train on ALFWorld Clean, select on Clean only, then measure Pick Two transfer."""

import argparse
import fcntl
import json
import os
import random
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from experiment import ROOT, WORK, resolve_model, schedule_path, sha256_file
from learning_curve import adapter_path
from long_run import checkpoint_step, move_uncommitted, write_json
from long_schedule import alfworld_cases

CLEAN = "pick_clean_then_place_in_recep"
PICK_TWO = "pick_two_obj_and_place"
TOTAL = 150
WIDTH = 16
GROUP = 8
PPO_MINI = WIDTH * GROUP // 2
MILESTONES = (0, 10, 25, 50, 75, 100, 125, 150)
METHODS = ("grpo", "gigpo")


def read(path):
    return json.loads(path.read_text())


def family(path):
    return Path(path).parts[-3].split("-", 1)[0]


def dev_cases(task, count):
    source = read(ROOT / "manifests/valid_seen.json")
    cases = [row for row in source["games"] if row["family"] == task]
    if len(cases) != count or len({row["game_id"] for row in cases}) != count:
        raise ValueError(f"Expected {count} different {task} games")
    for row in cases:
        path = Path(row["game_id"])
        if path.parts[:2] != ("json_2.1.1", "valid_seen") or family(path) != task:
            raise ValueError(f"Unexpected development task: {path}")
    return {"split": "valid_seen", "games": cases}


def make_schedule(pool, inspect, seed):
    pool = sorted({path for path in pool if family(path) == CLEAN})
    if len(pool) < WIDTH:
        raise ValueError(f"Need at least {WIDTH} eligible Clean training games")
    rng = random.Random(seed)
    cache = {}
    rounds = []
    remaining = []
    for step in range(1, TOTAL + 1):
        if len(remaining) < WIDTH:
            # Finish the current pass before repeating games. Keep the boundary batch distinct.
            tail = set(remaining)
            shuffled = pool.copy()
            rng.shuffle(shuffled)
            remaining.extend(sorted(shuffled, key=tail.__contains__))
        batch, remaining = remaining[:WIDTH], remaining[WIDTH:]
        games = []
        for path in batch:
            if path not in cache:
                cache[path] = inspect(path)
            games.append(cache[path])
        rounds.append({"iteration": step, "games": games})
    return {"environment": "alfworld", "seed": seed, "eligible_games": len(pool),
            "family": CLEAN, "training_schedule": rounds}


def validate_schedule(schedule, seed):
    rounds = schedule["training_schedule"]
    if schedule["seed"] != seed or schedule.get("family") != CLEAN or len(rounds) != TOTAL:
        raise ValueError("Wrong seed, family or training length")
    for step, row in enumerate(rounds, 1):
        ids = [entry["game_id"] for entry in row["games"]]
        if row["iteration"] != step or len(ids) != WIDTH or len(set(ids)) != WIDTH:
            raise ValueError(f"Invalid task group at update {step}")
        for name in ids:
            path = Path(name)
            if path.parts[:2] != ("json_2.1.1", "train") or family(path) != CLEAN or ".." in path.parts:
                raise ValueError(f"Unexpected training task: {name}")


def pin(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Inputs have changed: {path}. Use a new ALF_WORK directory.")
    else:
        write_json(path, value)


def train(run, work, method, seed, gpus, model, start, end, *, preview=False):
    command = ["bash", str(ROOT / "tools/long_baseline.sh"), "alfworld", method, str(seed)]
    env = dict(os.environ, ALF_WORK=str(work), OUTPUT_DIR=str(run / "train"), MODEL_SIZE="1.5b",
               MODEL_PATH=str(model), GPUS=str(gpus), TRAIN_DATA_SIZE=str(WIDTH), GROUP_SIZE=str(GROUP),
               UPDATES=str(TOTAL), VAL_DATA_SIZE="2", GEN_BATCH="2", PPO_MINI_BATCH_SIZE=str(PPO_MINI),
               ALF_PREPARE_TEXT_BATCH="1",
               MAX_ENV_STEPS="50", MAX_PROMPT_LENGTH="2048", MAX_RESPONSE_LENGTH="512",
               SAVE_FREQ="5", TRAIN_ADAPTER_ONLY="0", ALFWORLD_ARCHIVE_ADAPTERS="1",
               RESUME_FROM_STEP=str(start), STOP_AT_UPDATE=str(end), ALF_OPTIMIZER_OFFLOAD="True",
               ALF_PARAM_OFFLOAD="False", ALF_COMPILE_ENTROPY=str(gpus == 1),
               PYTORCH_CUDA_ALLOC_CONF=f"expandable_segments:{gpus == 1}",
               RAY_CPUS=os.environ.get("RAY_CPUS", os.environ.get("SLURM_CPUS_PER_TASK", "6")),
               RAY_ADDRESS="local", OMP_NUM_THREADS="1", ROLLOUT_GPU_MEMORY_UTILIZATION="0.45")
    if preview:
        subprocess.run(command + ["--dry-run"], env=env, check=True)
        return
    if not start < end <= TOTAL:
        raise ValueError(f"Choose a target after {start}, at most {TOTAL}")
    jobs = run / "jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix=f"from-{start:03d}-", dir=jobs))
    move_uncommitted(run, attempt, start)
    env.update(TRAIN_LOG=str(attempt / "train.log"), TRAIN_METRICS_JSONL=str(attempt / "metrics.jsonl"),
               ALFWORLD_TRACE_DIR=str(attempt / "traces"))
    print(f"Training updates {start+1}–{end}. Segment logs: {attempt}", flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    if checkpoint_step(run, TOTAL, gpus) != end:
        raise ValueError("Training stopped without the expected full checkpoint")
    audit(attempt, start, end)


def audit(attempt, start, end):
    wins = mixed = outside = actions = 0
    unique = set()
    for offset in range(1, end - start + 1):
        episodes = read(attempt / "traces" / f"train-{offset:04d}.json")["episodes"]
        counts = Counter(ep["game_id"] for ep in episodes)
        unique.update(counts)
        if len(counts) != WIDTH or any(family(g) != CLEAN or n != GROUP for g, n in counts.items()):
            raise ValueError(f"Unexpected rollout composition at update {start+offset}")
        solved = Counter(ep["game_id"] for ep in episodes if ep["end"] == "won")
        wins += sum(solved.values())
        mixed += sum(0 < n < GROUP for n in solved.values())
        for ep in episodes:
            before = ep["initial"]
            for step in ep["steps"]:
                actions += 1
                outside += step["action"] not in before["admissible_commands"]
                before = step["after"]
    groups = (end - start) * WIDTH
    result = {"start_exclusive": start, "end": end, "wins": wins, "episodes": groups * GROUP,
              "distinct_games": len(unique), "rollouts_per_game_per_update": GROUP,
              "groups_with_both_outcomes": mixed, "groups": groups, "outside_menu": outside, "actions": actions}
    write_json(attempt / "audit.json", result)
    print(json.dumps(result))


def evaluate(work, model, base_sha, run, step, *, launch):
    manifest = work / "schedules/valid_seen.json"
    games = read(manifest)["games"]
    dest = work / (run.name if step else "base") / f"step-{step}"
    adapter = adapter_path(run, step) if step else None
    weights = sha256_file(adapter / "adapter_model.safetensors") if adapter else None
    expected = {"manifest_sha256": sha256_file(manifest), "base_sha256": base_sha,
                "adapter_sha256": weights, "batch": 1, "max_steps": 50, "greedy": True,
                "max_new_tokens": 256, "limit": len(games)}
    summary = dest / "summary.json"
    if not summary.exists():
        if not launch:
            raise ValueError(f"Run 'clean {run.name}' first. Missing {summary}")
        command = [sys.executable, str(ROOT / "tools/long_eval.py"), "run", "valid_seen",
                   "--model-path", str(model), "--batch", "1", "--limit", str(len(games)),
                   "--output", str(dest)]
        if adapter:
            command.extend(["--adapter", str(adapter)])
        subprocess.run(command, env=dict(os.environ, ALF_WORK=str(work), PYTHONHASHSEED="17"), check=True)
    if read(dest / "settings.json") != expected:
        raise ValueError(f"Unexpected evaluator inputs: {dest}")
    wins = set()
    for idx, game in enumerate(games):
        row, = read(dest / f"games-{idx:04d}.json")
        if any(row[key] != value for key, value in game.items()) or not isinstance(row["won"], bool):
            raise ValueError(f"Unexpected game at {dest}, index {idx}")
        if row["won"]:
            wins.add(game["game_id"])
    result = read(summary)
    if (result["games"], result["won"]) != (len(games), len(wins)):
        raise ValueError(f"Incomplete or inconsistent results: {dest}")
    print(f"{work.name} {run.name if step else 'base'} step {step}: {len(wins)}/{len(games)}")
    return wins


def select_step(scores):
    threshold = max(9, scores[0] + 5)
    for step in range(50, TOTAL + 1, 25):
        if min(scores.get(step - 25, -1), scores.get(step, -1)) >= threshold:
            return step
    return None


def execute(args, work, gpus):
    schedule = work / "schedules" / schedule_path("alfworld", args.seed, TOTAL, WIDTH).name
    clean = work / "clean"
    if args.action == "prepare" and not schedule.exists():
        pool, inspect, _ = alfworld_cases()
        data = make_schedule(pool, inspect, args.seed)
        validate_schedule(data, args.seed)
        pin(schedule, data)
    if not schedule.exists():
        raise ValueError("Run prepare first")
    data = read(schedule)
    validate_schedule(data, args.seed)
    pin(clean / "schedules/valid_seen.json", dev_cases(CLEAN, 27))
    pin(work / "protocol.json", {"seed": args.seed, "schedule_sha256": sha256_file(schedule),
                                 "groups": WIDTH, "rollouts": GROUP, "updates": TOTAL, "gpus": gpus})
    if args.action == "prepare":
        unique = {g["game_id"] for row in data["training_schedule"] for g in row["games"]}
        print(f"{schedule}: {len(unique)} distinct Clean games, {WIDTH} x {GROUP} = {WIDTH * GROUP} "
              f"trajectories per update, at most {TOTAL * WIDTH * GROUP} per method")
        return

    model = resolve_model("1.5b", os.environ.get("MODEL_PATH"))
    checksums = (ROOT / "autodl/base-model.sha256").read_text().splitlines()
    for line in checksums:
        expected, name = line.split()
        if name not in ("README.md", "LICENSE") and sha256_file(model / name) != expected:
            raise ValueError(f"Unexpected base asset: {name}")
    base_sha = next(line.split()[0] for line in checksums if line.endswith("  model.safetensors"))
    run = work / args.method
    start = checkpoint_step(run, TOTAL, gpus)
    scores = {}
    for step in MILESTONES:
        if step > start:
            break
        wins = evaluate(clean, model, base_sha, run, step, launch=args.action == "clean")
        scores[step] = len(wins)
        if select_step(scores):
            break
    selected = select_step(scores)
    print(f"Clean target {max(9, scores[0] + 5)}/27 at two consecutive 25-step checks. Selected: {selected}")
    if args.action == "clean":
        return
    if args.action == "train":
        if selected:
            raise ValueError(f"Clean target met at {selected}. Run transfer {args.method}.")
        boundary = next((x for x in (5, *MILESTONES[1:]) if x > start), TOTAL)
        if args.to > boundary:
            raise ValueError(f"Stop at or before {boundary} and review the results first")
        train(run, work, args.method, args.seed, gpus, model, start, args.to)
        return
    if not selected:
        raise ValueError("Clean target not reached. Pick Two stays closed.")
    pick = work / "pick-two"
    pin(run / "selection.json", {"step": selected, "clean_wins": {str(s): n for s, n in scores.items()},
                                  "adapter_sha256": sha256_file(adapter_path(run, selected) / "adapter_model.safetensors")})
    pin(pick / "schedules/valid_seen.json", dev_cases(PICK_TWO, 24))
    before = evaluate(pick, model, base_sha, run, 0, launch=True)
    after = evaluate(pick, model, base_sha, run, selected, launch=True)
    result = {"step": selected, "games": 24, "base_wins": len(before), "clean_model_wins": len(after),
              "gained": sorted(after - before), "lost": sorted(before - after)}
    write_json(run / "transfer.json", result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare")
    for name in ("preview", "clean", "train", "transfer"):
        cmd = commands.add_parser(name)
        cmd.add_argument("method", choices=METHODS)
        if name == "train":
            cmd.add_argument("--to", type=int, required=True, help="Absolute end update for this segment")
    args = parser.parse_args()
    gpus = int(os.environ.get("GPUS", "1"))
    if args.seed < 0 or gpus not in (1, 2):
        parser.error("Use a nonnegative seed and GPUS=1 or 2")
    os.environ.setdefault("ALFWORLD_DATA", str(WORK / "alfworld"))
    work = WORK / "clean-transfer" / f"{WIDTH}x{GROUP}" / f"seed-{args.seed}"
    if args.action == "preview":
        train(work / args.method, work, args.method, args.seed, gpus, "", 0, 1, preview=True)
        return
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, work, gpus)


if __name__ == "__main__":
    main()
