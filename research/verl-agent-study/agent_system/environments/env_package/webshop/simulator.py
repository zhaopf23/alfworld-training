"""WebShop/Pyserini entry point, executed with Python 3.10 and no GPU."""

import argparse
import hashlib
import json
import os
import random
import sys
import traceback
from pathlib import Path


def hash_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def data_paths(source, profile):
    suffix = "_1000" if profile == "small" else ""
    data = source / "data"
    return data / f"items_shuffle{suffix}.json", data / f"items_ins_v2{suffix}.json"


def index_path(source, profile):
    return source / "search_engine" / ("indexes_1k" if profile == "small" else "indexes")


class Simulator:
    def __init__(self, source, profile, slots):
        from web_agent_site.envs.web_agent_text_env import SimServer, WebAgentTextEnv

        products, attributes = data_paths(source, profile)
        small = profile == "small"
        index = index_path(source, profile)
        if not index.is_dir():
            raise FileNotFoundError(f"Missing WebShop index {index}; run tools/setup_webshop.sh {profile}")
        if not (source / f"data-{profile}.sha256").is_file():
            raise FileNotFoundError(f"Missing WebShop data fingerprint for {profile}; run tools/setup_webshop.sh")
        random.seed(42)
        self.server = SimServer(
            42, "http://127.0.0.1:3000", str(products), str(attributes),
            num_products=1000 if small else None, human_goals=not small,
        )
        self.cases = [
            {"goal_id": idx, "asin": goal["asin"], "goal_sha256": hash_json(goal)}
            for idx, goal in enumerate(self.server.goals)
        ]
        self.catalog = {
            "cases": self.cases,
            "sha256": hash_json([profile, (source / f"data-{profile}.sha256").read_text(), self.cases]),
        }
        self.slots = [
            WebAgentTextEnv(observation_mode="text", server=self.server, session_prefix=f"slot{i}-")
            for i in range(slots)
        ]
        self.rows = []

    def reset(self, goal_ids):
        if len(goal_ids) > len(self.slots) or not goal_ids:
            raise ValueError("Invalid number of WebShop sessions")
        obs, infos = [], []
        for env, goal_id in zip(self.slots, goal_ids):
            if not 0 <= goal_id < len(self.cases):
                raise ValueError(f"Invalid goal ID {goal_id}")
            self.server.user_sessions.pop(env.session, None)
            text, _ = env.reset(session=goal_id)
            case = self.cases[goal_id]
            actual = self.server.user_sessions[env.session]["goal"]
            if hash_json(actual) != case["goal_sha256"]:
                raise ValueError(f"Reset returned a different task for {goal_id}")
            obs.append(text)
            infos.append({
                **case, "instruction": env.instruction_text,
                "available_actions": env.get_available_actions(), "won": False, "task_score": 0.0,
            })
        self.rows = list(zip(obs, [0.0] * len(obs), [False] * len(obs), infos))
        return obs, infos

    def step(self, actions):
        if len(actions) != len(self.rows) or not actions:
            raise ValueError("One action is required per WebShop session")
        next_rows = []
        for env, action, (old_obs, _, ended, old_info) in zip(self.slots, actions, self.rows):
            if ended:
                next_rows.append((old_obs, 0.0, True, old_info))
                continue
            initial_session = env.session
            obs, score, done, _ = env.step(action)
            won = bool(done and score == 1.0)
            available = {"has_search_bar": False, "clickables": []} if done else env.get_available_actions()
            info = {**old_info, "available_actions": available, "task_score": float(score), "won": won}
            if done:
                self.server.user_sessions.pop(initial_session, None)
            next_rows.append((obs, 10.0 if won else 0.0, bool(done), info))
        self.rows = next_rows
        return list(zip(*next_rows, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("profile", choices=("small", "full"))
    parser.add_argument("slots", type=int)
    args = parser.parse_args()
    # Keep Java and Python dependency logs off the JSON protocol stream.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1) as replies:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.path.insert(0, str(args.source))
        simulator = Simulator(args.source, args.profile, args.slots)
        commands = {"catalog": lambda _: simulator.catalog, "reset": simulator.reset, "step": simulator.step}
        for line in sys.stdin:
            try:
                msg = json.loads(line)
                value = commands[msg["operation"]](msg["values"])
                replies.write(json.dumps({"value": value}, allow_nan=False) + "\n")
            except Exception as exc:
                traceback.print_exc()
                replies.write(json.dumps({"error": str(exc)}) + "\n")
                break


if __name__ == "__main__":
    main()
