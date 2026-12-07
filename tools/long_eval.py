"""Freeze the development cases, then evaluate a cached base or LoRA."""

import argparse
import json
import os
import sys
from collections import Counter
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace

from experiment import MODELS, ROOT, WORK, evaluation_path, model_sha256, resolve_model, sha256_file, webshop_profile

sys.path.insert(0, str(ROOT / "research/verl-agent-study"))
ALF_ROOT = Path(os.environ.setdefault("ALFWORLD_DATA", str(WORK / "alfworld"))).resolve()
ALF_SPLITS = {"valid_seen": "eval_in_distribution", "valid_unseen": "eval_out_of_distribution"}


def save_json(path, value):
    pending = path.with_name(f".{path.name}.{os.getpid()}.part")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    pending.replace(path)


def prepare(environment, split):
    if environment == "alfworld":
        from agent_system.environments.env_package.alfworld.envs import (
            ALFWORLD_TW_CONFIG, get_environment, load_config_file,
        )
        from agent_system.environments.env_package.alfworld.replay_data import game_identity
        from examples.gigpo_trainer.alfworld_attribution import ReplayGame

        config = load_config_file(ALFWORLD_TW_CONFIG)
        env = get_environment(config["env"]["type"])(config, train_eval=ALF_SPLITS[split])
        cases = []
        for path in sorted(set(env.game_files)):
            with ReplayGame(path) as game:
                cases.append({
                    **game_identity(path, ALF_ROOT),
                    "family": Path(path).parts[-3].split("-")[0],
                    "initial_state_sha256": game.state["facts_sha256"],
                })
        return {"split": split, "games": cases}

    from agent_system.environments.env_package.webshop.client import WebShopClient, split_cases

    profile = webshop_profile()
    with WebShopClient(profile, slots=0) as client:
        return {
            "split": "dev", "environment": "webshop", "profile": profile,
            "catalog_sha256": client.catalog["sha256"],
            "games": split_cases(client.catalog, profile, "dev"),
        }


def play_alfworld(cases, policy, cap, split):
    from examples.gigpo_trainer.alfworld_protocol_eval import ReplayGame, checked_game, play

    with ExitStack() as stack:
        games = [stack.enter_context(ReplayGame(checked_game(ALF_ROOT, case, split))) for case in cases]
        if any(game.state["facts_sha256"] != case["initial_state_sha256"] for game, case in zip(games, cases, strict=True)):
            raise ValueError("Opening differs from the manifest")
        histories = play(games, policy, cap)
        return [
            {**case, "won": bool(game.state["won"]), "steps": history}
            for case, game, history in zip(cases, games, histories, strict=True)
        ]


def play_webshop(cases, policy, cap, client, limit):
    from agent_system.environments.env_manager import WebshopEnvironmentManager
    from agent_system.environments.env_package.webshop import webshop_projection

    class FixedBatch:
        def reset(self):
            return client.call("reset", [case["goal_id"] for case in cases])

        def step(self, actions):
            return client.call("step", actions)

    config = SimpleNamespace(env=SimpleNamespace(history_length=2))
    manager = WebshopEnvironmentManager(FixedBatch(), webshop_projection, config)
    observations, infos = manager.reset(None)
    if [row["goal_sha256"] for row in infos] != [case["goal_sha256"] for case in cases]:
        raise ValueError("WebShop openings differ from the manifest")
    histories = [[] for _ in cases]
    active = list(range(len(cases)))
    for _ in range(cap):
        actions = [""] * len(cases)
        for index, response in zip(active, policy.generate([observations["text"][i] for i in active], limit=limit), strict=True):
            actions[index] = response
        observations, _, done, infos = manager.step(actions)
        for index in active:
            histories[index].append({
                "response": actions[index], "done": bool(done[index]),
                "action_valid": bool(infos[index]["is_action_valid"]),
                "task_score": infos[index]["task_score"],
            })
        active = [index for index in active if not done[index]]
        if not active:
            break
    return [
        {**case, "won": info["won"], "task_score": info["task_score"], "steps": history}
        for case, info, history in zip(cases, infos, histories, strict=True)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("split", choices=("dev", *ALF_SPLITS))
    parser.add_argument("--env", choices=("alfworld", "webshop"), default="alfworld")
    parser.add_argument("--model-size", choices=MODELS, default="1.5b")
    parser.add_argument("--model-path", default=os.environ.get("MODEL_PATH"))
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    is_webshop = args.env == "webshop"
    split = args.split
    if split == "dev" and not is_webshop:
        split = "valid_seen"
    if is_webshop:
        if split == "valid_unseen":
            parser.error("WebShop supports the development split")
        split = "dev"
    manifest = evaluation_path(args.env, split)
    if args.action == "prepare":
        if manifest.exists():
            raise SystemExit(f"Manifest already exists: {manifest}")
        result = prepare(args.env, split)
        if not result["games"]:
            raise SystemExit("Empty evaluation split")
        manifest.parent.mkdir(parents=True, exist_ok=True)
        save_json(manifest, result)
        print(manifest)
        return

    if args.output is None or args.batch < 1 or (args.limit is not None and args.limit < 1):
        parser.error("run requires --output and positive batch/case counts")
    saved_manifest = json.loads(manifest.read_text())
    cases = saved_manifest["games"][:args.limit]
    if not cases:
        raise ValueError("No evaluation cases")
    model = resolve_model(args.model_size, args.model_path)
    cap = 15 if is_webshop else 50
    settings = {
        "manifest_sha256": sha256_file(manifest), "base_sha256": model_sha256(model),
        "adapter_sha256": sha256_file(args.adapter / "adapter_model.safetensors") if args.adapter else None,
        "batch": args.batch, "max_steps": cap, "greedy": True, "max_new_tokens": 256,
    }
    if args.limit is not None:
        settings["limit"] = args.limit
    args.output.mkdir(parents=True, exist_ok=True)
    marker = args.output / "settings.json"
    if marker.exists() and json.loads(marker.read_text()) != settings:
        raise SystemExit("Output belongs to a different evaluation")
    save_json(marker, settings)

    from examples.gigpo_trainer.alfworld_protocol_eval import ModelPolicy

    backend = nullcontext()
    if is_webshop:
        from agent_system.environments.env_package.webshop.client import WebShopClient

        backend = WebShopClient(webshop_profile(), slots=min(args.batch, len(cases)))
    rows = []
    with backend as client:
        if is_webshop and client.catalog["sha256"] != saved_manifest["catalog_sha256"]:
            raise ValueError("WebShop evaluation catalog differs from the development manifest")
        policy = ModelPolicy(
            model, args.adapter, "cuda", bf16=args.model_size == "7b",
            prompt_limit=4096 if is_webshop else 2048, truncate=is_webshop,
        )
        id_key = "goal_id" if is_webshop else "game_id"
        for offset in range(0, len(cases), args.batch):
            batch = cases[offset:offset + args.batch]
            dest = args.output / f"games-{offset:04}.json"
            if dest.exists():
                saved = json.loads(dest.read_text())
                if [row[id_key] for row in saved] != [case[id_key] for case in batch]:
                    raise ValueError("Saved cases differ from the manifest")
            else:
                saved = (
                    play_webshop(batch, policy, cap, client, settings["max_new_tokens"])
                    if is_webshop else play_alfworld(batch, policy, cap, split)
                )
                save_json(dest, saved)
            rows.extend(saved)

    summary = {"games": len(rows), "won": sum(row["won"] for row in rows)}
    if is_webshop:
        summary["mean_task_score"] = sum(row["task_score"] for row in rows) / len(rows)
    else:
        total = Counter(row["family"] for row in rows)
        wins = Counter(row["family"] for row in rows if row["won"])
        summary["families"] = {family: {"won": wins[family], "games": total[family]} for family in sorted(total)}
    save_json(args.output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
