"""Validate training against the manifest and summarize paired ALFWorld outcomes."""

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

from agent_system.environments.env_package.alfworld.training_tasks import picked_target


def read(path):
    return json.loads(Path(path).read_text())


def stages(row):
    name = Path(row["game_id"]).parts[-3].split("-")
    family, target, destination = name[0], name[1].lower(), name[3].lower()
    before = row["initial"]
    first = None
    available = False
    required_verb = {
        "pick_clean_then_place_in_recep": "clean",
        "pick_cool_then_place_in_recep": "cool",
        "pick_heat_then_place_in_recep": "heat",
    }.get(family)
    processed, placed, placed_after_processing, lit = set(), set(), set(), False
    for step, event in enumerate(row["steps"], 1):
        command, after = event["action"], event["after"]
        pool = before["admissible_commands"]
        available |= any(a.startswith(f"take {target} ") for a in pool)
        if first is None and picked_target(target, command, before, after):
            first = step
        if command in pool and before["facts_sha256"] != after["facts_sha256"]:
            obs = after["observation"].strip()
            match = re.match(rf"You (clean|heat|cool) the ({re.escape(target)} \d+) using the ", obs)
            if match and match[1] == required_verb:
                processed.add(match[2])
            match = re.match(
                rf"You move the ({re.escape(target)} \d+) to the {re.escape(destination)} \d+\.", obs
            )
            if match:
                placed.add(match[1])
                if match[1] in processed:
                    placed_after_processing.add(match[1])
            if command.startswith(f"use {destination} ") and obs.startswith(
                f"You turn on the {destination} "
            ):
                lit = True
        before = after
    available |= any(a.startswith(f"take {target} ") for a in before["admissible_commands"])
    return dict(
        family=family,
        available=available,
        first_pickup_step=first,
        processed=sorted(processed),
        placed=sorted(placed),
        processed_and_placed=sorted(placed_after_processing),
        lamp_used=lit,
        won=bool(before["won"]),
    )


def audit_training(directory, first, last, coefficient, schedule):
    groups = []
    expected = {r["iteration"]: r["games"] for r in schedule["training_schedule"]}
    for iteration in range(first, last + 1):
        trace = read(directory / "traces" / f"train-{iteration - first + 1:04d}.json")["episodes"]
        actor = read(directory / "traces" / f"actor-input-{iteration:04d}.json")
        if len(trace) != 8 or len(actor) != sum(len(e["steps"]) for e in trace):
            raise ValueError(f"Missing trajectories or actor rows at step {iteration}")
        rows_by_slot = defaultdict(list)
        for row in actor:
            rows_by_slot[row["slot"]].append(row)
        for group, game in enumerate(expected[iteration]):
            original, shaped, advantages, group_ids, identities = [], [], [], set(), set()
            for slot in range(group * 4, group * 4 + 4):
                episode = trace[slot]
                if (
                    episode["game_id"],
                    episode["game_sha256"],
                    episode["initial"]["facts_sha256"],
                    episode["group"],
                    episode["replicate"],
                ) != (game["game_id"], game["game_sha256"], game["initial_state_sha256"], group, slot % 4):
                    raise ValueError(f"Training group differs at {iteration}/{slot}")
                metrics = stages(episode)
                pickup = metrics["first_pickup_step"]
                steps = episode["steps"]
                if [i for i, s in enumerate(steps, 1) if s["first_target_pickup"]] != (
                    [] if pickup is None else [pickup]
                ):
                    raise ValueError("First-pickup markers differ from environment evidence")
                if any(s["pickup_bonus"] != coefficient * int(s["first_target_pickup"]) for s in steps):
                    raise ValueError("Pickup reward differs from assigned arm")
                rows = sorted(rows_by_slot[slot], key=lambda r: r["turn"])
                if [r["turn"] for r in rows] != list(range(1, len(steps) + 1)):
                    raise ValueError("Actor turn indices differ from trace")
                env_return = 10 * metrics["won"] + coefficient * int(pickup is not None)
                ids = {r["trajectory"] for r in rows}
                if len(ids) != 1:
                    raise ValueError("Multiple actor trajectories in a rollout slot")
                identities.update(ids)
                for row in rows:
                    group_ids.add(row["group"])
                    base = 10 * metrics["won"] - 0.1 * (not row["valid"])
                    bonus = int(pickup is not None)
                    if row["environment_return"] != env_return or not math.isclose(
                        row["score"], base + coefficient * bonus, abs_tol=2e-6
                    ):
                        raise ValueError("Actor reward differs from recorded episode and action penalty")
                    original.append(base)
                    shaped.append(base + bonus)
                    advantages.append(row["advantage"])
            if len(identities) != 4 or len(group_ids) != 1:
                raise ValueError("Actor group does not contain four distinct trajectories")
            actual = shaped if coefficient else original
            center, dispersion = mean(actual), stdev(actual)
            for value, advantage in zip(actual, advantages, strict=True):
                # Float32 centering in the trainer can dominate nearly constant groups.
                if dispersion > 1e-5 and not math.isclose(
                    (value - center) / (dispersion + 1e-6), advantage, abs_tol=1e-4
                ):
                    raise ValueError("Measured GRPO advantages differ from the normalized training scores")
            groups.append(
                dict(
                    iteration=iteration,
                    game_id=game["game_id"],
                    rows=len(original),
                    original_varied=len(set(original)) > 1,
                    shaped_varied=len(set(shaped)) > 1,
                    nonzero_advantages=sum(abs(a) > 1e-6 for a in advantages),
                )
            )
    return {
        "groups": groups,
        "newly_varied": sum(not g["original_varied"] and g["shaped_varied"] for g in groups),
    }


def cases(directory):
    return {r["game_id"]: r for f in sorted(directory.glob("case-*.json")) if (r := read(f))}


def compare(root, end, historical):
    result = {}
    for phase in ("development", "historical", "qa"):
        arms = [cases(root / f"{arm}{end}" / phase) for arm in ("A", "B")]
        required = 16 if phase == "historical" else 12
        if len(arms[0]) != required or arms[0].keys() != arms[1].keys():
            raise ValueError(f"Incomplete paired evaluation: {phase}")
        records = []
        if phase == "qa":
            source = cases(root / "step12" / "qa") or cases(root / "step12" / "facts")
            for key, a in arms[0].items():
                b, pre = arms[1][key], source[key]
                records.append(
                    dict(game_id=key, truth=a["truth"], base=pre["label"], A=a["label"], B=b["label"])
                )
            result[phase] = {
                "games": records,
                "changes": {
                    arm: {
                        "unknown_to_correct": sum(
                            r["base"] == "UNKNOWN" and r[arm] == r["truth"] for r in records
                        ),
                        "correct_to_other": sum(
                            r["base"] == r["truth"] and r[arm] != r["truth"] for r in records
                        ),
                    }
                    for arm in ("A", "B")
                },
            }
            continue
        base_games = historical if phase == "historical" else cases(root / "step12" / phase)
        if base_games.keys() != arms[0].keys():
            raise ValueError("Starting and endpoint evaluation cases differ")
        for key, a in arms[0].items():
            b = arms[1][key]
            if a["initial"] != b["initial"] or a["initial"] != base_games[key]["initial"]:
                raise ValueError("Paired openings differ")
            records.append(dict(game_id=key, A=stages(a), B=stages(b), base=stages(base_games[key])))
        counts = Counter((r["A"]["won"], r["B"]["won"]) for r in records)
        families = {}
        for arm in ("A", "B"):
            families[arm] = {}
            for name in sorted({r[arm]["family"] for r in records}):
                subset = [r[arm] for r in records if r[arm]["family"] == name]
                families[arm][name] = dict(
                    games=len(subset),
                    won=sum(r["won"] for r in subset),
                    picked=sum(r["first_pickup_step"] is not None for r in subset),
                    picked_and_won=sum(r["first_pickup_step"] is not None and r["won"] for r in subset),
                )
        result[phase] = dict(
            A_only=counts[True, False],
            B_only=counts[False, True],
            both=counts[True, True],
            neither=counts[False, False],
            families=families,
            games=records,
        )
    return result
