"""Replay ALFWorld failures and compare two actions from the same state."""

import argparse
import json
import os
import random
import time
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from agent_system.environments.env_manager import AlfWorldEnvironmentManager
from agent_system.environments.env_package.alfworld import alfworld_projection
from agent_system.environments.env_package.alfworld.envs import ALFWORLD_TW_CONFIG, load_config_file
from agent_system.environments.env_package.alfworld.replay_data import (
    facts_sha256,
    game_identity,
    snapshot,
    write_json,
)


TASK_TYPES = (
    "pick_and_place_simple",
    "look_at_obj_in_light",
    "pick_clean_then_place_in_recep",
)
TRAIN_SPLIT = Path("json_2.1.1/train")


class ReplayGame:
    """Single TextWorld instance with the same ALFWorld prompt and action projection as training."""

    def __init__(self, path):
        import textworld
        from textworld.envs.wrappers import Limit

        from agent_system.environments.env_package.alfworld.alfworld.agents.environment.alfred_tw_env import (
            AlfredDemangler,
            AlfredInfos,
        )

        limits = load_config_file(ALFWORLD_TW_CONFIG)["dagger"]["training"]
        self.native = textworld.start(
            str(path),
            textworld.EnvInfos(won=True, admissible_commands=True, facts=True),
            wrappers=[
                partial(Limit, max_episode_steps=limits["max_nb_steps_per_episode"]),
                AlfredDemangler,
                AlfredInfos,
            ],
        )
        config = SimpleNamespace(env=SimpleNamespace(history_length=2))
        self.manager = AlfWorldEnvironmentManager(self, alfworld_projection, config)

    def __enter__(self):
        self.prompt = self.manager.reset(None)[0]["text"][0]
        return self

    def __exit__(self, *exc):
        self.native.close()

    def _set_state(self, state, done=False):
        self.get_admissible_commands = [state["admissible_commands"]]
        info = {
            "extra.gamefile": state.get("extra.gamefile"),
            "facts_sha256": facts_sha256(state["facts"]),
            "observation_text": state.feedback,
            "admissible_commands": state["admissible_commands"],
            "won": state["won"],
        }
        self.state = snapshot(info, done)
        return [info]

    def reset(self):
        state = self.native.reset()
        return [state.feedback], None, self._set_state(state)

    def step(self, commands):
        if self.state["done"]:
            raise ValueError("Attempted to step a finished game")
        self.last_command = commands[0]
        state, _, done = self.native.step(self.last_command)
        return [state.feedback], None, [10.0 * state["won"]], [done], self._set_state(state, done)

    def advance(self, *, response=None, action=None):
        if action is None:
            output = self.manager.step([response])
        else:
            output = self.manager.step_commands([action], [True])
        self.prompt = output[0]["text"][0]
        return {"response": response, "action": self.last_command, "after": self.state}

    def plan(self):
        # TextWorld 1.7.0's planner is called only when choosing the forced alternative.
        return self.native._pddl_state.replan(self.native._entity_infos)


def restore(game, initial, prefix):
    if game.state != initial:
        raise ValueError("Replay did not reproduce the initial state")
    for index, step in enumerate(prefix, start=1):
        if game.advance(action=step["action"])["after"] != step["after"]:
            raise ValueError(f"Replay did not reproduce state after action {index}: {step['action']!r}")


def resolve_game(task, data_root):
    game_file = data_root / task["game_id"]
    actual = game_identity(game_file, data_root)
    expected = {key: task[key] for key in ("game_id", "game_sha256")}
    if actual != expected or not Path(actual["game_id"]).is_relative_to(TRAIN_SPLIT):
        raise ValueError(f"Training game identity or checksum differs: {game_file}")
    return game_file


def verify_trace(data_root, path):
    batch = json.loads(path.read_text())
    if batch["version"] != 1 or batch["phase"] != "train":
        raise ValueError("Expected a version 1 training trace")
    for episode in batch["episodes"]:
        with ReplayGame(resolve_game(episode, data_root)) as game:
            restore(game, episode["initial"], episode["steps"])
        print(f"Verified {episode['trajectory_id']}: {len(episode['steps'])} transitions", flush=True)


def prepare(data_root, args):
    train_root = data_root / TRAIN_SPLIT
    rng = random.Random(args.seed)
    tasks = []
    for task_type in TASK_TYPES:
        games = sorted(train_root.glob(f"{task_type}-*/trial_*/game.tw-pddl"))
        rng.shuffle(games)
        selected = 0
        for game_file in games:
            relative_name = game_file.relative_to(train_root).as_posix()
            if "movable" in relative_name or "Sliced" in relative_name:
                continue
            if not game_file.with_name("traj_data.json").is_file():
                continue
            if not json.loads(game_file.read_text()).get("solvable"):
                continue
            tasks.append({"task_type": task_type, **game_identity(game_file, data_root)})
            selected += 1
            if selected == args.per_type:
                break
        if selected != args.per_type:
            raise ValueError(f"Only {selected} usable training games for {task_type} under {train_root}")
    write_json(args.manifest, {"version": 1, "selection_seed": args.seed, "tasks": tasks})
    print(f"Wrote {len(tasks)} hashed ALFWorld training games to {args.manifest}", flush=True)


def preflight(data_root, tasks, args):
    results = []
    for task in tasks:
        path = resolve_game(task, data_root)
        with ReplayGame(path) as source:
            initial = source.state
            plan = source.plan()
            if not plan:
                raise ValueError(f"TextWorld planner could not solve {task['game_id']}")
            prefix = [source.advance(action=action) for action in plan[:-1]]
            checkpoint = source.state
            alternative = plan[-1]
            if alternative not in checkpoint["admissible_commands"]:
                raise ValueError(f"Planner returned an inadmissible action: {alternative!r}")
            # The positive control spends the last allowed move on a non-progress action.
            original = "look" if "look" in checkpoint["admissible_commands"] else "pass"

        outcomes = {"original": [], "alternative": []}
        for label, action in (("original", original), ("alternative", alternative)):
            for _ in range(args.samples):
                with ReplayGame(path) as game:
                    restore(game, initial, prefix)
                    outcomes[label].append(game.advance(action=action)["after"])
        original_wins = sum(state["won"] for state in outcomes["original"])
        alternative_wins = sum(state["won"] for state in outcomes["alternative"])
        if original_wins or alternative_wins != args.samples:
            raise ValueError(f"Positive control failed on {task['game_id']}")
        results.append({
            **task, "initial": initial, "prefix_actions": [step["action"] for step in prefix],
            "checkpoint": checkpoint, "original": original, "alternative": alternative,
            "original_wins": original_wins, "alternative_wins": alternative_wins,
            "replicates": args.samples,
        })
        print(f"Replay verified: {task['game_id']} ({original_wins}/{args.samples} vs "
              f"{alternative_wins}/{args.samples})", flush=True)
    write_json(args.output, {"mode": "planner_positive_control", "cases": results})


class ReferencePolicy:
    def __init__(self, args):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the GPU probe. Use --device cpu for a local check.")
        self.torch = torch
        self.args = args
        self.tokenizer = AutoTokenizer.from_pretrained(
            args.model_path, padding_side="left", local_files_only=True
        )
        dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            args.model_path, dtype=dtype, local_files_only=True
        ).to(args.device).eval()

    def generate(self, prompts, seed):
        self.torch.manual_seed(seed)
        results = []
        for offset in range(0, len(prompts), self.args.generation_batch_size):
            batch = prompts[offset:offset + self.args.generation_batch_size]
            texts = [
                self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
                )
                for prompt in batch
            ]
            inputs = self.tokenizer(
                texts, return_tensors="pt", padding=True, add_special_tokens=False
            ).to(self.args.device)
            width = inputs["input_ids"].shape[1]
            if width > self.args.max_prompt_tokens:
                raise ValueError(f"Prompt width {width} exceeds {self.args.max_prompt_tokens}")
            sampling = self.args.temperature > 0
            with self.torch.inference_mode():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=self.args.max_new_tokens,
                    do_sample=sampling,
                    temperature=self.args.temperature if sampling else None,
                    top_p=1.0 if sampling else None,
                    top_k=0 if sampling else None,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            results.extend(self.tokenizer.batch_decode(output[:, width:], skip_special_tokens=True))
        return results


def run_policy(games, policy, steps, seed):
    trajectories = [[] for _ in games]
    for turn in range(steps):
        active = [index for index, game in enumerate(games) if not game.state["done"]]
        if not active:
            break
        responses = policy.generate([games[index].prompt for index in active], seed + turn)
        for index, response in zip(active, responses, strict=True):
            trajectories[index].append(games[index].advance(response=response))
    return trajectories


def choose_intervention(path, origins):
    # After at least one turn, pick the earliest invalid/repeated command in the first unsuccessful
    # trajectory that has a legal planner alternative. A later outcome is never
    # used to select between alternative actions.
    for origin in origins:
        if origin["won"]:
            continue
        seen = set()
        before = origin["initial"]
        with ReplayGame(path) as game:
            restore(game, before, [])
            for index, step in enumerate(origin["steps"][:-1]):
                action = step["action"].strip()
                state_action = (before["facts_sha256"], action)
                if index > 0 and (action not in before["admissible_commands"] or state_action in seen):
                    plan = game.plan()
                    if plan and plan[0] != action and plan[0] in before["admissible_commands"]:
                        return origin, index, plan[0]
                seen.add(state_action)
                before = game.advance(action=step["action"])["after"]
                if before != step["after"]:
                    raise ValueError(f"Origin replay diverged at action {index + 1}")
    return None


def sample_origins(paths, policy, args):
    with ExitStack() as stack:
        games = [stack.enter_context(ReplayGame(path)) for path in paths for _ in range(args.origins)]
        initials = [game.state for game in games]
        tracks = run_policy(games, policy, args.max_steps, args.seed)
        origins = [
            {"initial": initial, "steps": steps, "won": game.state["won"]}
            for initial, steps, game in zip(initials, tracks, games, strict=True)
        ]
    return [origins[offset:offset + args.origins] for offset in range(0, len(origins), args.origins)]


def probe_case(path, task, origins, policy, args, seed):
    started = time.monotonic()
    record = {**task, "seed": seed, "origins": origins}
    intervention = choose_intervention(path, origins)
    if intervention is None:
        return {**record, "status": "no_eligible_failed_transition", "wall_s": time.monotonic() - started}

    origin, index, alternative = intervention
    prefix = origin["steps"][:index]
    original = origin["steps"][index]["action"]
    before = prefix[-1]["after"] if prefix else origin["initial"]
    labels = [label for _ in range(args.samples) for label in ("original", "alternative")]
    remaining = args.max_steps - index - 1
    branch_seed = seed + 100
    with ExitStack() as stack:
        games = [stack.enter_context(ReplayGame(path)) for _ in labels]
        forced_steps = []
        for label, game in zip(labels, games, strict=True):
            restore(game, origin["initial"], prefix)
            forced_steps.append(game.advance(action=original if label == "original" else alternative))
        tracks = run_policy(games, policy, remaining, branch_seed)
        branches = [
            {"arm": label, "forced": forced, "steps": steps, "won": game.state["won"]}
            for label, forced, steps, game in zip(labels, forced_steps, tracks, games, strict=True)
        ]
    wins = {
        label: sum(branch["won"] for branch in branches if branch["arm"] == label)
        for label in ("original", "alternative")
    }
    return {
        **record, "status": "paired", "step": index + 1, "checkpoint": before,
        "original": original, "alternative": alternative, "samples_per_arm": args.samples,
        "remaining_steps": remaining, "branch_seed": branch_seed, "branches": branches,
        "wins": wins, "alternative_minus_original": (wins["alternative"] - wins["original"]) / args.samples,
        "wall_s": time.monotonic() - started,
    }


def probe(data_root, tasks, args):
    files = [resolve_game(task, data_root) for task in tasks]
    args.output.mkdir(parents=True, exist_ok=False)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    write_json(args.output / "settings.json", settings)
    policy = ReferencePolicy(args)
    origin_started = time.monotonic()
    origins_by_task = sample_origins(files, policy, args)
    origin_seconds = time.monotonic() - origin_started
    write_json(args.output / "origins.json", {
        "seed": args.seed,
        "wall_s": origin_seconds,
        "cases": [{**task, "origins": origins} for task, origins in zip(tasks, origins_by_task, strict=True)],
    })
    print(f"Recorded {len(tasks) * args.origins} reference trajectories in {origin_seconds:.1f}s", flush=True)
    summary = []
    for number, (path, task, origins) in enumerate(zip(files, tasks, origins_by_task, strict=True), start=1):
        case = probe_case(path, task, origins, policy, args, args.seed + number * 1000)
        name = f"case-{number:02d}.json"
        write_json(args.output / name, case)
        row = {k: v for k, v in case.items() if k not in {"origins", "branches", "checkpoint"}}
        row["file"] = name
        summary.append(row)
        write_json(args.output / "summary.json", {
            "cases": summary, "planned_cases": len(tasks), "origin_wall_s": origin_seconds
        })
        print(f"{task['task_type']}: {case['status']} {case.get('wins', '')} "
              f"in {case['wall_s']:.1f}s", flush=True)


def positive_int(arg):
    value = int(arg)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=os.environ.get("ALFWORLD_DATA"))
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_cmd = commands.add_parser("prepare", help="Select and hash a fixed set of training games")
    prepare_cmd.add_argument("--manifest", type=Path, required=True)
    prepare_cmd.add_argument("--per-type", type=positive_int, default=2)
    prepare_cmd.add_argument("--seed", type=int, default=20261123)
    verify_cmd = commands.add_parser("verify-trace", help="Replay every recorded transition in a training batch")
    verify_cmd.add_argument("trace", type=Path)
    for name in ("preflight", "probe"):
        command = commands.add_parser(name)
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--samples", type=positive_int, default=4)
        command.add_argument("--limit", type=positive_int)
        if name == "probe":
            command.add_argument("--model-path", required=True)
            command.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
            command.add_argument("--origins", type=positive_int, default=1)
            command.add_argument("--max-steps", type=positive_int, default=30)
            command.add_argument("--max-new-tokens", type=positive_int, default=256)
            command.add_argument("--max-prompt-tokens", type=positive_int, default=2048)
            command.add_argument("--generation-batch-size", type=positive_int, default=8)
            command.add_argument("--temperature", type=float, default=1.0)
            command.add_argument("--seed", type=int, default=7300)
    args = parser.parse_args()
    if args.data_root is None:
        parser.error("set ALFWORLD_DATA or pass --data-root before the subcommand")
    data_root = args.data_root.resolve(strict=True)
    if args.command == "prepare":
        prepare(data_root, args)
        return
    if args.command == "verify-trace":
        verify_trace(data_root, args.trace)
        return
    manifest = json.loads(args.manifest.read_text())
    if manifest["version"] != 1 or not manifest["tasks"]:
        parser.error("expected a non-empty version 1 game manifest")
    tasks = manifest["tasks"][:args.limit]
    if args.command == "preflight":
        preflight(data_root, tasks, args)
    else:
        if args.temperature < 0 or args.max_steps < 3:
            parser.error("probe requires a non-negative temperature and at least three steps")
        probe(data_root, tasks, args)


if __name__ == "__main__":
    main()
