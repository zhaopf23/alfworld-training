"""Batched, frozen step-12 continuation experiment on the three archived ALFWorld states."""

import argparse
import fcntl
import json
import time
from contextlib import ExitStack
from pathlib import Path

import torch

from agent_system.environments.env_package.alfworld.replay_data import file_sha256, write_json
from agent_system.environments.env_package.alfworld.training_tasks import checked_game
from examples.gigpo_trainer.alfworld_attribution import ReplayGame, restore
from examples.gigpo_trainer.alfworld_protocol_eval import ModelPolicy, play
from examples.gigpo_trainer.run_alfworld_protocol import SOURCE_SHA


class BatchedPolicy:
    def __init__(self, model, width):
        self.model = model
        self.width = width
        self.calls = self.rows = 0

    def generate(self, prompts, seeds):
        outputs = []
        offset = 0
        while offset < len(prompts):
            end = min(offset + self.width, len(prompts))
            try:
                responses = self.model.generate(prompts[offset:end], seeds[offset:end])
            except torch.cuda.OutOfMemoryError:
                if end - offset == 1:
                    raise
            else:
                if len(responses) != end - offset:
                    raise RuntimeError("Incomplete generation batch")
                outputs.extend(responses)
                self.calls += 1
                self.rows += len(responses)
                offset = end
                continue
            # The failing generate frame must release its tensors before retry.
            self.width = max(1, (end - offset) // 2)
            torch.cuda.empty_cache()
            print(f"Retrying uncommitted prompts with batch size {self.width}", flush=True)
        return outputs


def run_case(case, data, policy, seeds, cap):
    started = time.monotonic()
    path = checked_game(data, case, "train")
    prefix, actions = case["prefix"], case["actions"]
    if len(set(actions)) != 2 or len(actions) != 2 or len(prefix) >= cap:
        raise ValueError("Expected two distinct actions with a decision inside the episode budget")
    branches = [(seed, action) for seed in seeds for action in actions]
    calls, rows = policy.calls, policy.rows
    with ExitStack() as stack:
        games, forced = [], []
        for _, action in branches:
            game = stack.enter_context(ReplayGame(path))
            restore(game, case["initial"], prefix)
            if (
                game.state["facts_sha256"] != case["state_sha256"]
                or action not in game.state["admissible_commands"]
            ):
                raise ValueError("Archived state or action differs")
            forced.append(game.advance(action=action))
            games.append(game)
        tracks = play(games, policy, cap - len(prefix) - 1, [seed for seed, _ in branches])
        results = [
            dict(seed=seed, action=action, forced=first, steps=steps, won=bool(game.state["won"]))
            for (seed, action), first, steps, game in zip(branches, forced, tracks, games, strict=True)
        ]
    seconds = time.monotonic() - started
    return dict(
        trajectory_id=case["trajectory_id"],
        game_id=case["game_id"],
        branches=results,
        wins={a: sum(r["won"] for r in results if r["action"] == a) for a in actions},
        wall_seconds=seconds,
        decisions=policy.rows - rows,
        generate_calls=policy.calls - calls,
        decisions_per_second=(policy.rows - rows) / seconds,
        effective_batch_cap=policy.width,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", choices=(2, 4, 8), type=int, default=8)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if file_sha256(args.adapter / "adapter_model.safetensors") != SOURCE_SHA:
        raise ValueError("Expected the archived step-12 LoRA weights")
    if not torch.cuda.is_available():
        raise RuntimeError("The frozen model run requires CUDA")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract = dict(
            manifest_sha256=file_sha256(args.manifest),
            adapter_sha256=SOURCE_SHA,
            model=str(args.model.resolve()),
            batch_size=args.batch_size,
            gpu=torch.cuda.get_device_name(),
        )
        settings = args.output / "settings.json"
        if settings.exists() and json.loads(settings.read_text()) != contract:
            raise ValueError("Output belongs to a different run")
        write_json(settings, contract)
        policy = None
        results = []
        for i, case in enumerate(manifest["cases"]):
            target = args.output / f"case-{i + 1:02}.json"
            if target.exists():
                result = json.loads(target.read_text())
            else:
                if policy is None:
                    policy = BatchedPolicy(ModelPolicy(args.model, args.adapter, "cuda"), args.batch_size)
                torch.cuda.reset_peak_memory_stats()
                result = run_case(case, args.data, policy, manifest["seeds"], manifest["max_steps"])
                result["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
                write_json(target, result)
            results.append({k: v for k, v in result.items() if k != "branches"})
            print(results[-1], flush=True)
        write_json(args.output / "summary.json", results)


if __name__ == "__main__":
    main()
