"""Build the deterministic, train-only schedule shared by GRPO and GiGPO."""

import argparse
import json
import os
import random
import sys
import tempfile

from experiment import ROOT, WORK, schedule_path, webshop_profile

sys.path.insert(0, str(ROOT / "research/verl-agent-study"))


def alfworld_cases():
    root = os.environ.setdefault("ALFWORLD_DATA", str(WORK / "alfworld"))
    from agent_system.environments.env_package.alfworld.envs import (
        ALFWORLD_TW_CONFIG, get_environment, load_config_file,
    )
    from agent_system.environments.env_package.alfworld.replay_data import game_identity
    from examples.gigpo_trainer.alfworld_attribution import ReplayGame

    config = load_config_file(ALFWORLD_TW_CONFIG)
    env = get_environment(config["env"]["type"])(config, train_eval="train")
    pool = sorted(set(env.game_files))

    def inspect(path):
        with ReplayGame(path) as game:
            return {**game_identity(path, root), "initial_state_sha256": game.state["facts_sha256"]}

    return pool, inspect, {}


def webshop_cases():
    from agent_system.environments.env_package.webshop.client import WebShopClient, split_cases

    profile = webshop_profile()
    with WebShopClient(profile, slots=0) as backend:
        catalog = backend.catalog
    cases = {case["goal_id"]: case for case in split_cases(catalog, profile, "train")}
    return sorted(cases), cases.__getitem__, {"profile": profile, "catalog_sha256": catalog["sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("--env", choices=("alfworld", "webshop"), default="alfworld")
    parser.add_argument("--updates", type=int, default=150)
    parser.add_argument("--games-per-update", type=int, default=16)
    args = parser.parse_args()
    if args.updates < 1 or args.games_per_update < 1:
        parser.error("updates and games per update must be positive")
    out = schedule_path(args.env, args.seed, args.updates, args.games_per_update)
    if out.exists():
        raise SystemExit(f"Schedule already exists: {out}")
    pool, inspect, metadata = (alfworld_cases if args.env == "alfworld" else webshop_cases)()
    if args.games_per_update > len(pool):
        parser.error(f"Only {len(pool)} eligible training tasks")
    rng = random.Random(args.seed)
    cache = {}
    schedule = []
    for update in range(1, args.updates + 1):
        cases = []
        for candidate in rng.sample(pool, args.games_per_update):
            if candidate not in cache:
                cache[candidate] = inspect(candidate)
            cases.append(cache[candidate])
        schedule.append({"iteration": update, "games": cases})
        if update == 1 or update % 10 == 0:
            print(f"Schedule {args.seed}: {update}/{args.updates} updates, {len(cache)} distinct tasks", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=out.parent, delete=False) as target:
        temporary = target.name
        json.dump({
            "environment": args.env, "seed": args.seed, "eligible_games": len(pool),
            "training_schedule": schedule, **metadata,
        }, target, indent=2, ensure_ascii=False)
        target.write("\n")
    try:
        os.link(temporary, out)
    finally:
        os.unlink(temporary)
    print(out)


if __name__ == "__main__":
    main()
