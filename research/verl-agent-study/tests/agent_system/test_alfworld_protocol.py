"""Offline regression tests for the paired protocol. Real-game replay uses ALFWORLD_PROTOCOL_DATA."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from agent_system.environments.env_package.alfworld.training_tasks import save_reward_audit
from examples.gigpo_trainer import alfworld_protocol_eval as ev
from examples.gigpo_trainer.alfworld_protocol_report import stages


class ScriptPolicy:
    def generate(self, prompts, seeds=None, limit=256):
        if limit == 24:
            return ["UNKNOWN" for _ in prompts]
        return [
            "<action>move statue 2 to sidetable 1</action>"
            if "State judgment: YES" in p
            else "<action>look</action>"
            for p in prompts
        ]


def test_actor_input_alignment(tmp_path):
    batch = SimpleNamespace(
        batch={
            "response_mask": torch.tensor([[1, 1, 0]]),
            "advantages": torch.tensor([[0.5, 0.5, 0.0]]),
            "token_level_rewards": torch.tensor([[0.0, 1.0, 0.0]]),
        },
        non_tensor_batch={
            "alfworld_slot_turn": ["7/2"],
            "episode_rewards": [1.0],
            "is_action_valid": [True],
            "uid": ["group"],
            "traj_uid": ["trajectory"],
        },
    )
    save_reward_audit(tmp_path, 13, batch, False)
    assert json.loads((tmp_path / "actor-input-0013.json").read_text())[0] == dict(
        advantage=0.5,
        environment_return=1.0,
        valid=True,
        slot=7,
        turn=2,
        tokens=2,
        score=1.0,
        group="group",
        trajectory="trajectory",
    )


@pytest.mark.skipif("ALFWORLD_PROTOCOL_DATA" not in os.environ, reason="requires the study game files")
def test_replay_and_scoring_for_all_cases():
    root = Path(__file__).resolve().parents[2]
    protocol = Path(os.environ["ALFWORLD_PROTOCOL_MANIFESTS"])
    manifest, schedule = ev.read(protocol / "cases.json"), ev.read(protocol / "schedule.json")
    data = Path(os.environ["ALFWORLD_PROTOCOL_DATA"])
    policy = ScriptPolicy()
    previous = {e["game_id"]: e for e in ev.read(root / manifest["retrieval_trace"])["episodes"]}
    for i, case in enumerate(manifest["fact_cases"]):
        result = ev.fact_result(case, data, root, policy, manifest["paired_action_seeds"], False)
        assert len(result["pairs"]) == 2
        if i == 0:
            assert [p["hits"] for p in result["pairs"]] == [[False, True], [False, True]]
        for p in result["pairs"]:
            assert (
                p["prompts"][0].replace("State judgment: UNKNOWN", "State judgment: " + case["truth"])
                == p["prompts"][1]
            )
    for case in manifest["retrieval_cases"]:
        assert (
            len(ev.retrieval_result(case, previous[case["game_id"]], data, policy, [7300, 7301])["pairs"])
            == 2
        )
    groups = [("train", x) for row in schedule["training_schedule"] for x in row["games"]]
    groups += [("valid_seen", x) for x in schedule["development"]]
    for split, c in groups:
        path = ev.checked_game(data, c, split)
        with ev.ReplayGame(path) as game:
            start = game.state
            events = []
            for action in ev.read(path)["walkthrough"][:30]:
                if game.state["done"]:
                    break
                assert action in game.state["admissible_commands"]
                events.append(game.advance(action=action))
            metrics = stages(dict(game_id=c["game_id"], initial=start, steps=events))
            assert metrics["won"] and len(events) == c["expert_steps"]
            assert metrics["first_pickup_step"] == c["expert_first_pickup"]
            family = metrics["family"]
            if "then_place" in family:
                assert metrics["processed_and_placed"]
            elif "two" in family:
                assert len(metrics["placed"]) == 2
            elif "light" in family:
                assert metrics["lamp_used"]
            else:
                assert metrics["placed"]


def test_credit_batch_retry_preserves_rows_and_paired_seeds():
    from examples.gigpo_trainer.run_alfworld_credit_pairs import BatchedPolicy

    class Model:
        def generate(self, prompts, seeds):
            if len(prompts) > 2:
                raise torch.cuda.OutOfMemoryError("simulated")
            return list(zip(prompts, seeds, strict=True))

    prompts = list("abcdefgh")
    seeds = [1, 1, 2, 2, 3, 3, 4, 4]
    batched = BatchedPolicy(Model(), 8)
    assert batched.generate(prompts, seeds) == list(zip(prompts, seeds, strict=True))
    assert (batched.width, batched.rows, batched.calls) == (2, 8, 4)
