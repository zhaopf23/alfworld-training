"""Compare archived ALFWorld action advantages and verify action pairs in TextWorld on CPU."""

import argparse
import json
import multiprocessing
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from agent_system.environments.env_package.alfworld import alfworld_projection
from agent_system.environments.env_package.alfworld.replay_data import write_json
from examples.gigpo_trainer.alfworld_attribution import ReplayGame, resolve_game, restore
from gigpo.core_gigpo import compute_gigpo_outcome_advantage, compute_step_discounted_returns
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage

ROOT = Path(__file__).resolve().parents[2]
FIRST = ROOT / "runs/autodl-alfworld-4090d48-20261123-2236/current"
SOURCES = {
    "initial_grpo": FIRST / "paired/grpo/traces",
    "initial_gigpo": FIRST / "paired/gigpo/traces",
    "continued_grpo": ROOT / "runs/alfworld-grpo-followup-20261125-210851/raw/traces",
    "A20_grpo": ROOT / "runs/alfworld-pickup-20261127-225037/raw/A20/traces",
}
TOL = 1e-4


def read(path):
    return json.loads(path.read_text())


def unpack_rows(episodes):
    rows = []
    for slot, episode in enumerate(episodes):
        before = episode["initial"]
        won = episode["steps"][-1]["after"]["won"]
        for turn, step in enumerate(episode["steps"], 1):
            commands = tuple(sorted(before["admissible_commands"]))
            actions, valid = alfworld_projection([step["response"]], [commands])
            assert actions[0] == step["action"] and step.get("pickup_bonus", 0) == 0
            rows.append(
                dict(
                    slot=slot,
                    turn=turn,
                    group=episode["group"],
                    action=actions[0],
                    obs=before["observation"],
                    facts=before["facts_sha256"],
                    commands=commands,
                    legal=actions[0] in commands,
                    valid=bool(valid[0]),
                    won=won,
                    reward=10.0 * step["after"]["won"],
                )
            )
            before = step["after"]
    return rows


def advantages(rows, include_format):
    def array(key):
        return np.array([r[key] for r in rows])

    groups, slots = array("group"), array("slot")
    batch = SimpleNamespace(
        batch={"input_ids": torch.zeros(len(rows), 1)},
        non_tensor_batch=dict(rewards=array("reward"), traj_uid=slots, active_masks=np.ones(len(rows))),
    )
    discounted = compute_step_discounted_returns(batch, gamma=0.95)
    penalty = torch.from_numpy((~array("valid")).astype("float32")) * (-0.1 if include_format else 0)
    score = (torch.from_numpy(array("won").astype("float32")) * 10 + penalty)[:, None]
    mask = torch.ones_like(score)
    result = {"grpo": compute_grpo_outcome_advantage(score, mask, groups, slots)[0][:, 0].numpy()}
    for name, extra in [("gigpo", None), ("legal_split", "commands"), ("facts_split", "facts")]:
        keys = [r["obs"] if extra is None else json.dumps([r["obs"], r[extra]]) for r in rows]
        result[name] = compute_gigpo_outcome_advantage(
            score,
            discounted + penalty,
            mask,
            np.array(keys, dtype=object),
            groups,
            slots,
            mode="mean_std_norm",
            step_advantage_w=1.0,
        )[0][:, 0].numpy()
    return result


def group_stats(rows):
    stats = Counter()
    for extra in [None, "commands", "facts"]:
        groups = defaultdict(list)
        for r in rows:
            groups[(r["group"], r["obs"], r.get(extra))].append(r)
        for members in groups.values():
            if extra is None and len(members) > 1:
                stats["repeated_text_groups"] += 1
                stats["mixed_facts"] += len({r["facts"] for r in members}) > 1
                stats["mixed_commands"] += len({r["commands"] for r in members}) > 1
            if len({r["action"] for r in members if r["legal"]}) >= 2:
                stats["rows_two_actions_" + (extra or "text")] += len(members)
    return stats


def game_file(episode, archive, root):
    name = episode["game_id"]
    if not (root / name).resolve().is_relative_to(root):
        raise ValueError(name)
    if not (root / name).exists():
        archive.extract(name, root)
    return resolve_game(episode, root)


def verify_saved(archive, root):
    results = []
    for file in sorted((FIRST / "attribution").glob("case-*.json")):
        case = read(file)
        if case["status"] != "paired":
            continue
        path = game_file(case, archive, root)
        (origin,) = case["origins"]
        wins = Counter()
        for branch in case["branches"]:
            with ReplayGame(path) as game:
                restore(game, origin["initial"], origin["steps"][: case["step"] - 1])
                assert game.state == case["checkpoint"]
                assert branch["forced"]["action"] == case[branch["arm"]]
                restore(game, case["checkpoint"], [branch["forced"], *branch["steps"]])
                assert game.state["won"] == branch["won"]
                wins[branch["arm"]] += int(game.state["won"])
        assert wins == case["wins"]
        results.append(
            dict(
                case=file.stem,
                wins=dict(wins),
                branches=len(case["branches"]),
                legal={
                    arm: case[arm] in case["checkpoint"]["admissible_commands"]
                    for arm in ("original", "alternative")
                },
            )
        )
    return results


def planner_pair(path, initial, prefix, actions, remaining):
    with ReplayGame(path) as game:
        restore(game, initial, prefix)
        initial_plan = game.plan()
    if not initial_plan:
        return dict(status="no_initial_plan")
    budget = min(len(initial_plan), remaining)
    arms = []
    for action in actions:
        with ReplayGame(path) as game:
            restore(game, initial, prefix)
            assert action in game.state["admissible_commands"]
            game.advance(action=action)
            plan = [] if game.state["done"] else game.plan()
            if not plan and not game.state["done"] and budget > 1:
                return dict(status="no_branch_plan")
            executed = [action]
            for cmd in plan[: budget - 1]:
                if game.state["done"]:
                    break
                game.advance(action=cmd)
                executed.append(cmd)
            arms.append(dict(action=action, won=bool(game.state["won"]), commands=executed))
    return dict(status="completed", budget=budget, arms=arms)


class PlannerWorker:
    """Run native search in a process that can be stopped when a state is expensive."""

    def __init__(self):
        self.pool = None

    def compare(self, *args):
        if self.pool is None:
            self.pool = multiprocessing.get_context("spawn").Pool(1)
        try:
            return self.pool.apply_async(planner_pair, args).get(timeout=18)
        except multiprocessing.TimeoutError:
            self.close()
            return dict(status="search_timeout")

    def close(self):
        if self.pool:
            self.pool.terminate()
            self.pool.join()
            self.pool = None


def paired_probes(rows, episodes, scores, archive, root, seen, max_steps, worker):
    # Match game, decision turn, observation, facts and available commands.
    states = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        if r["legal"]:
            key = (episodes[r["slot"]]["game_id"], r["turn"], r["facts"], r["obs"], r["commands"], r["group"])
            states[key][r["action"]].append(i)
    results = []
    for key, acts in states.items():
        game_id, turn, facts, *_ = key
        identity = (game_id, facts)
        if len(acts) < 2 or identity in seen:
            continue
        pair = sorted(acts)[:2]
        episode = episodes[rows[acts[pair[0]][0]]["slot"]]
        path = game_file(episode, archive, root)
        prefix = episode["steps"][: turn - 1]
        outcome = worker.compare(path, episode["initial"], prefix, pair, max_steps - turn + 1)
        for arm in outcome.get("arms", []):
            indices = acts[arm["action"]]
            arm["slots"] = [rows[i]["slot"] for i in indices]
            arm["samples"] = len(indices)
            arm["advantages"] = {k: float(np.mean(v[indices])) for k, v in scores.items()}
        results.append(
            dict(
                game=game_id,
                game_sha256=episode["game_sha256"],
                facts=facts,
                reference_trajectory=episode["trajectory_id"],
                turn=turn,
                selected_actions=pair,
                **outcome,
            )
        )
        seen.add(identity)
        if len(results) == 2:
            break
    return results


def audit(archive, root, worker):
    totals, probes, seen = {}, [], set()
    max_error = 0
    for source, directory in SOURCES.items():
        counts = Counter()
        print("Auditing", source, flush=True)
        actor_files = sorted(directory.glob("actor-input-*.json")) if source == "A20_grpo" else []
        files = sorted(directory.glob("train-*.json"))
        assert len(files) == (4 if source.startswith("initial") else 8)
        for index, file in enumerate(files):
            batch = read(file)
            episodes = batch["episodes"]
            rows = unpack_rows(episodes)
            best = advantages(rows, include_format=False)
            actual = advantages(rows, include_format=True)
            counts.update(group_stats(rows))
            counts.update(
                batches=1,
                episodes=len(episodes),
                wins=sum(e["steps"][-1]["after"]["won"] for e in episodes),
                rows=len(rows),
            )
            for group in {r["group"] for r in rows}:
                counts["mixed_outcome_groups"] += len({r["won"] for r in rows if r["group"] == group}) > 1
                counts["groups"] += 1
            for name in ["grpo", "gigpo"]:
                counts[name + "_terminal_nonzero"] += int((np.abs(best[name]) > TOL).sum())
                counts[name + "_with_format_nonzero"] += int((np.abs(actual[name]) > TOL).sum())
            for name in ["legal_split", "facts_split"]:
                counts[name + "_changed_terminal"] += int((np.abs(best[name] - best["gigpo"]) > TOL).sum())
                counts[name + "_opposite_terminal"] += int(
                    (
                        (best[name] * best["gigpo"] < 0)
                        & (np.abs(best[name]) > TOL)
                        & (np.abs(best["gigpo"]) > TOL)
                    ).sum()
                )
            if actor_files:
                recorded = {(r["slot"], r["turn"]): r for r in read(actor_files[index])}
                assert len(recorded) == len(rows)
                for i, r in enumerate(rows):
                    actor = recorded[(r["slot"], r["turn"])]
                    assert actor["valid"] == r["valid"] and actor["tokens"] > 0
                    assert abs(actor["score"] - (10 * r["won"] - 0.1 * (not r["valid"]))) < TOL
                    max_error = max(max_error, abs(actor["advantage"] - actual["grpo"][i]))
            pair_scores = {**best, "grpo_with_format": actual["grpo"], "gigpo_with_format": actual["gigpo"]}
            for p in paired_probes(
                rows, episodes, pair_scores, archive, root, seen, batch["max_steps"], worker
            ):
                probes.append(dict(source=source, batch=file.name, **p))
        totals[source] = dict(counts)
    assert max_error < TOL
    ranks = {
        name: Counter()
        for name in ("grpo", "gigpo", "legal_split", "facts_split", "grpo_with_format", "gigpo_with_format")
    }
    for p in probes:
        if p["status"] != "completed":
            continue
        a, b = p["arms"]
        if a["won"] == b["won"]:
            continue
        for name, tally in ranks.items():
            diff = (a["advantages"][name] - b["advantages"][name]) * (1 if a["won"] else -1)
            tally["tie" if abs(diff) <= TOL else "agree" if diff > 0 else "reverse"] += 1
    return dict(
        sources=totals,
        max_archived_actor_error=float(max_error),
        oracle_pairs=probes,
        oracle_ordering={k: dict(v) for k, v in ranks.items()},
        saved_replays=verify_saved(archive, root),
    )


def replay_matched_suffixes(report, archive, root):
    """Cross the two first actions with every archived continuation from the sampled pair."""
    cases = []
    for pair in report["oracle_pairs"]:
        if pair["status"] != "completed":
            continue
        arms = pair["arms"]
        if arms[0]["won"] == arms[1]["won"]:
            continue
        episodes = read(SOURCES[pair["source"]] / pair["batch"])["episodes"]
        index = pair["turn"] - 1
        ref = next(e for e in episodes if e["trajectory_id"] == pair["reference_trajectory"])
        game = game_file(ref, archive, root)
        tracks = []
        for donor in arms:
            for slot in donor["slots"]:
                episode = episodes[slot]
                suffix = episode["steps"][index + 1 :]
                outcomes = {}
                for arm in arms:
                    with ReplayGame(game) as env:
                        restore(env, ref["initial"], ref["steps"][:index])
                        assert env.state["facts_sha256"] == pair["facts"]
                        env.advance(action=arm["action"])
                        for step in suffix:
                            if env.state["done"]:
                                break
                            env.advance(action=step["action"])
                        outcomes[arm["action"]] = bool(env.state["won"])
                assert outcomes[donor["action"]] == episode["steps"][-1]["after"]["won"]
                tracks.append(
                    dict(
                        donor=episode["trajectory_id"],
                        recorded_first_action=donor["action"],
                        suffix_length=len(suffix),
                        outcomes=outcomes,
                    )
                )
        cases.append(
            dict(
                source=pair["source"],
                batch=pair["batch"],
                game=pair["game"],
                turn=pair["turn"],
                planner_winning_action=next(a["action"] for a in arms if a["won"]),
                wins={a["action"]: sum(t["outcomes"][a["action"]] for t in tracks) for a in arms},
                tracks=tracks,
            )
        )
    return dict(cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", required=True, type=Path, help="ALFWorld game archive")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--paired-report", type=Path, help="Replay archived continuations on the planner-discordant pairs"
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(args.games) as archive:
        root = Path(folder).resolve()
        if args.paired_report:
            report = replay_matched_suffixes(read(args.paired_report), archive, root)
        else:
            worker = PlannerWorker()
            try:
                report = audit(archive, root, worker)
            finally:
                worker.close()
    write_json(args.output, report)
