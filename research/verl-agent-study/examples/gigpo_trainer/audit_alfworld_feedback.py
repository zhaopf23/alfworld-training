"""Inject one incorrect terminal training label in each archived mixed-outcome group."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from agent_system.environments.env_package.alfworld.replay_data import write_json
from examples.gigpo_trainer.audit_alfworld_credit import SOURCES, TOL, advantages, read, unpack_rows


def ordered_pairs(rows, labels, subset, scores):
    """Rank each true winning trajectory against each true failure by its mean action advantage."""
    values = {
        slot: float(np.mean([score for row, score in zip(rows, scores, strict=True) if row["slot"] == slot]))
        for slot in subset
    }
    counts = Counter()
    for win in (slot for slot in subset if labels[slot]):
        for loss in (slot for slot in subset if not labels[slot]):
            diff = values[win] - values[loss]
            counts["tie" if abs(diff) <= TOL else "correct" if diff > 0 else "reversed"] += 1
    return counts


def audit():
    details = []
    totals = {}
    for source, folder in SOURCES.items():
        for batch in sorted(folder.glob("train-*.json")):
            episodes = read(batch)["episodes"]
            rows = unpack_rows(episodes)
            labels = [episode["steps"][-1]["after"]["won"] for episode in episodes]
            clean = advantages(rows, include_format=False)
            for group in sorted({episode["group"] for episode in episodes}):
                slots = [i for i, e in enumerate(episodes) if e["group"] == group]
                if len({labels[i] for i in slots}) != 2:
                    continue
                experiments = {}
                for scenario in ["clean", "false_negative", "false_positive"]:
                    altered_scores = clean
                    chosen = None
                    if scenario != "clean":
                        chosen = next(i for i in slots if labels[i] == (scenario == "false_negative"))
                        changed = [r.copy() for r in rows]
                        turns = len(episodes[chosen]["steps"])
                        for r in changed:
                            if r["slot"] == chosen:
                                r["won"] = not labels[chosen]
                                r["reward"] = 10.0 * r["won"] * (r["turn"] == turns)
                        altered_scores = advantages(changed, include_format=False)
                    rankings = {}
                    for method in ("grpo", "gigpo"):
                        counts = ordered_pairs(rows, labels, slots, altered_scores[method])
                        rankings[method] = dict(counts)
                        totals.setdefault(scenario, {}).setdefault(method, Counter()).update(counts)
                    experiments[scenario] = dict(changed_slot=chosen, rankings=rankings)
                details.append(
                    dict(
                        source=source,
                        batch=batch.name,
                        group=group,
                        slots=slots,
                        true_winners=[i for i in slots if labels[i]],
                        scenarios=experiments,
                    )
                )
    return dict(groups=details, rankings=totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    write_json(parser.parse_args().output, audit())
