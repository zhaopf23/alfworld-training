"""Build the shared train-only game schedule on the target machine, once per seed."""
import argparse
import os
import random
import sys
from pathlib import Path

bundle = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(bundle / "research/verl-agent-study"))

work = Path(os.environ.get("ALF_WORK", bundle / "work")).resolve()
root = Path(os.environ.get("ALFWORLD_DATA", work / "alfworld")).resolve()
os.environ["ALFWORLD_DATA"] = str(root)

from examples.gigpo_trainer.alfworld_attribution import ReplayGame
from agent_system.environments.env_package.alfworld.envs import (
    ALFWORLD_TW_CONFIG, get_environment, load_config_file,
)
from agent_system.environments.env_package.alfworld.replay_data import game_identity, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("--updates", type=int, default=150)
    parser.add_argument("--games-per-update", type=int, default=16)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("--updates must be positive")
    out = work / "schedules" / f"seed-{args.seed}-{args.updates}.json"
    if out.exists():
        raise SystemExit(f"Schedule already exists: {out}")
    config = load_config_file(ALFWORLD_TW_CONFIG)
    env = get_environment(config["env"]["type"])(config, train_eval="train")
    pool = sorted(set(env.game_files))
    if not 1 <= args.games_per_update <= len(pool):
        parser.error(f"--games-per-update must be between 1 and {len(pool)}")
    rng = random.Random(args.seed)
    cache = {}
    schedule = []
    for update in range(1, args.updates + 1):
        games = []
        for path in rng.sample(pool, args.games_per_update):
            if path not in cache:
                with ReplayGame(path) as game:
                    cache[path] = {**game_identity(path, root),
                                   "initial_state_sha256": game.state["facts_sha256"]}
            games.append(cache[path])
        schedule.append({"iteration": update, "games": games})
        if update == 1 or update % 10 == 0:
            print(f"Schedule {args.seed}: {update}/{args.updates} updates checked "
                  f"({len(cache)} distinct initial states)", flush=True)
    write_json(out, {"seed": args.seed, "eligible_games": len(pool), "training_schedule": schedule})
    print(out)


if __name__ == "__main__":
    main()
