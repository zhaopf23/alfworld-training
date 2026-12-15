"""Task selection and first-pickup scoring for the matched training experiment."""

import json
import random
from pathlib import Path

from .replay_data import file_sha256, write_json


def checked_game(root, entry, split):
    root = Path(root).resolve()
    path = (root / entry["game_id"]).resolve(strict=True)
    if not path.is_relative_to(root / "json_2.1.1" / split) or file_sha256(path) != entry["game_sha256"]:
        raise ValueError(f"Unexpected {split} game: {path}")
    return str(path)


class TrainingSchedule:
    def __init__(self, manifest, root, first_iteration, width):
        data = json.loads(Path(manifest).read_text())
        self.rounds = {}
        for row in data["training_schedule"]:
            entries = row["games"]
            if len(entries) != width or row["iteration"] in self.rounds:
                raise ValueError(f"Invalid schedule at iteration {row['iteration']}")
            self.rounds[row["iteration"]] = [
                (checked_game(root, entry, "train"), entry["initial_state_sha256"]) for entry in entries
            ]
        self.iteration = first_iteration

    def current(self):
        return self.rounds[self.iteration]


def picked_target(target, action, before, after):
    if action not in before["admissible_commands"] or before["facts_sha256"] == after["facts_sha256"]:
        return False
    obj, sep, source = action.removeprefix("take ").partition(" from ")
    kind, _, number = obj.rpartition(" ")
    return (
        action.startswith("take ")
        and bool(sep)
        and kind == target
        and number.isdigit()
        and after["observation"].strip() == f"You pick up the {obj} from the {source}."
    )


def assign_pickup_credit(trajectory, mode, trajectory_id):
    """Spend one point per verified pickup, on one active action in either arm."""
    if mode not in ("event", "placebo"):
        raise ValueError(f"Unknown turn credit mode: {mode}")
    active = [row for row in trajectory if row["active_masks"]]
    hits = [i for i, row in enumerate(active) if row["verified_first_pickup"]]
    if len(hits) > 1:
        raise ValueError("More than one first pickup in a trajectory")
    target = None
    if hits:
        target = hits[0] if mode == "event" else random.Random(trajectory_id).randrange(len(active))
    for index, row in enumerate(active):
        row["alfworld_turn_bonus"] = float(index == target)


def save_reward_audit(directory, iteration, batch, multi_turn):
    """Save the actual GRPO input scores and token-masked advantages before the actor update."""
    tensors, metadata = batch.batch, batch.non_tensor_batch
    mask = tensors["response_mask"].bool()
    if multi_turn:
        mask = tensors["loss_mask"][:, -mask.shape[1] :].bool()
    advantages = tensors["advantages"]
    counts = mask.sum(-1)
    if (counts == 0).any():
        raise ValueError("Scheduled GRPO row has no response tokens")
    minimum = advantages.masked_fill(~mask, float("inf")).amin(-1)
    maximum = advantages.masked_fill(~mask, -float("inf")).amax(-1)
    if not minimum.equal(maximum):
        raise ValueError("Scheduled GRPO row has unequal response-token advantages")
    scores = tensors["token_level_rewards"].sum(-1).tolist()
    rows = []
    for key, score, advantage, tokens, reward, valid, group, trajectory in zip(
        metadata["alfworld_slot_turn"],
        scores,
        minimum.tolist(),
        counts.tolist(),
        metadata["episode_rewards"],
        metadata["is_action_valid"],
        metadata["uid"],
        metadata["traj_uid"],
        strict=True,
    ):
        slot, turn = map(int, key.split("/"))
        rows.append(
            dict(
                slot=slot,
                turn=turn,
                score=score,
                advantage=advantage,
                tokens=tokens,
                environment_return=float(reward),
                valid=bool(valid),
                group=str(group),
                trajectory=str(trajectory),
            )
        )
    if "alfworld_turn_bonus" in metadata:
        for row, bonus in zip(rows, metadata["alfworld_turn_bonus"], strict=True):
            row["turn_bonus"] = float(bonus)
    write_json(Path(directory) / f"actor-input-{iteration:04d}.json", rows)
