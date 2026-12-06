import json

import pytest

from agent_system.environments.env_package.alfworld.replay_data import AlfWorldTraceRecorder
from examples.gigpo_trainer.alfworld_attribution import restore
from examples.gigpo_trainer.alfworld_pair_report import compare


def info(path=None, *, won=False, digest="same-state"):
    return {
        "extra.gamefile": path,
        "observation_text": "ALFWorld observation",
        "admissible_commands": ["look", "take mug"],
        "facts_sha256": digest,
        "won": won,
    }


def test_trace_records_exact_commands_and_stops_finished_episodes(tmp_path):
    game = tmp_path / "game.tw-pddl"
    game.write_text("a game")
    recorder = AlfWorldTraceRecorder(tmp_path / "traces", tmp_path, "train", 19, 2, 2)
    recorder.begin([info(game), info(game)])
    recorder.record(["<action>take mug</action>", "invalid"], ["take mug", "invalid"],
                    [info(won=True), info()], [True, False])
    recorder.record(["<action>look</action>"] * 2, ["look"] * 2, [info(won=True), info()], [True, False])
    a, b = json.loads((tmp_path / "traces" / "train-0001.json").read_text())["episodes"]
    assert (a["group"], a["env_seed"], b["group"], b["env_seed"]) == (0, 19, 0, 19)
    assert a["replicate"] == 0 and b["replicate"] == 1
    assert a["end"] == "won" and b["end"] == "step_limit"
    assert [(step["response"], step["action"]) for step in a["steps"]] == [
        ("<action>take mug</action>", "take mug")
    ]
    assert [step["action"] for step in b["steps"]] == ["invalid", "look"]


def test_replay_rejects_the_same_observation_with_different_facts():
    initial = {"observation": "same", "facts_sha256": "initial"}

    class Game:
        state = initial

        def advance(self, *, action):
            return {"after": {"observation": "same", "facts_sha256": "different"}}

    with pytest.raises(ValueError, match="did not reproduce state after action 1"):
        restore(Game(), initial, [{"action": "look", "after": initial}])


def test_matching_requires_the_same_initial_states_and_validation_tasks(tmp_path):
    game = tmp_path / "game.tw-pddl"
    game.write_text("a game")
    for method in ("grpo", "gigpo"):
        directory = tmp_path / method / "traces"
        for phase in ("train", "validation"):
            recorder = AlfWorldTraceRecorder(directory, tmp_path, phase, 0, 1, 1)
            for _ in range(1 if phase == "train" else 2):
                recorder.begin([info(game)])
                recorder.record(["text"], ["look"], [info(won=True)], [True])
    report = compare(tmp_path, steps=1, batch_tasks=1, group_size=1, validation_tasks=1)
    assert report["validation_totals"]["grpo"] == {"before": 1, "after": 1, "tasks": 1}
    path = tmp_path / "gigpo" / "traces" / "train-0001.json"
    batch = json.loads(path.read_text())
    batch["episodes"][0]["initial"]["facts_sha256"] = "other"
    path.write_text(json.dumps(batch))
    with pytest.raises(ValueError, match="initial state"):
        compare(tmp_path, steps=1, batch_tasks=1, group_size=1, validation_tasks=1)
