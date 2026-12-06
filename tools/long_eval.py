"""Freeze a split manifest, then run matched greedy evaluation on base or LoRA."""
import argparse
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path

bundle = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(bundle / "research/verl-agent-study"))
work = Path(os.environ.get("ALF_WORK", bundle / "work")).resolve()
root = Path(os.environ.get("ALFWORLD_DATA", work / "alfworld")).resolve()
os.environ["ALFWORLD_DATA"] = str(root)
from examples.gigpo_trainer.alfworld_protocol_eval import ModelPolicy, ReplayGame, checked_game, play
from agent_system.environments.env_package.alfworld.envs import (
    ALFWORLD_TW_CONFIG, get_environment, load_config_file,
)
from agent_system.environments.env_package.alfworld.replay_data import file_sha256, game_identity, write_json

splits = {"valid_seen": "eval_in_distribution", "valid_unseen": "eval_out_of_distribution"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("split", choices=splits)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    manifest = work / "schedules" / f"{args.split}.json"
    if args.action == "prepare":
        if manifest.exists():
            raise SystemExit(f"Manifest already exists: {manifest}")
        config = load_config_file(ALFWORLD_TW_CONFIG)
        env = get_environment(config["env"]["type"])(config, train_eval=splits[args.split])
        cases = []
        for path in sorted(set(env.game_files)):
            with ReplayGame(path) as game:
                family = Path(path).parts[-3].split("-")[0]
                cases.append({**game_identity(path, root), "family": family,
                              "initial_state_sha256": game.state["facts_sha256"]})
        if not cases:
            raise SystemExit("Empty split")
        write_json(manifest, {"split": args.split, "games": cases})
        print(manifest)
        return
    if args.output is None or args.batch < 1:
        parser.error("run requires --output, and --batch must be positive")
    cases = json.loads(manifest.read_text())["games"]
    model = bundle / "assets/Qwen2.5-1.5B-Instruct"
    settings = {"manifest_sha256": file_sha256(manifest), "base_sha256": file_sha256(model / "model.safetensors"),
                "adapter_sha256": file_sha256(args.adapter / "adapter_model.safetensors") if args.adapter else None,
                "batch": args.batch, "max_steps": 50, "greedy": True, "max_new_tokens": 256}
    args.output.mkdir(parents=True, exist_ok=True)
    marker = args.output / "settings.json"
    if marker.exists() and json.loads(marker.read_text()) != settings:
        raise SystemExit("Output belongs to a different evaluation")
    write_json(marker, settings)
    policy = ModelPolicy(model, args.adapter, "cuda")
    rows = []
    for offset in range(0, len(cases), args.batch):
        batch = cases[offset:offset + args.batch]
        dest = args.output / f"games-{offset:04}.json"
        if dest.exists():
            saved = json.loads(dest.read_text())
            if [r["game_id"] for r in saved] != [c["game_id"] for c in batch]:
                raise ValueError("Saved games differ from the manifest")
        else:
            with ExitStack() as stack:
                games = [stack.enter_context(ReplayGame(checked_game(root, c, args.split))) for c in batch]
                if any(g.state["facts_sha256"] != c["initial_state_sha256"] for g, c in zip(games, batch)):
                    raise ValueError("Opening differs from the manifest")
                histories = play(games, policy, 50)
                saved = [{**c, "won": bool(g.state["won"]), "steps": h}
                         for c, g, h in zip(batch, games, histories, strict=True)]
            write_json(dest, saved)
        rows.extend((r["family"], r["won"]) for r in saved)
    totals = {family: {"won": sum(w for f, w in rows if f == family),
                       "games": sum(f == family for f, _ in rows)} for family in sorted({f for f, _ in rows})}
    summary = {"games": len(rows), "won": sum(w for _, w in rows), "families": totals}
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
