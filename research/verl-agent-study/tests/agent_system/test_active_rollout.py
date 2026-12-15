"""Exercise trajectory alignment when environments finish at different steps."""

import numpy as np
from omegaconf import OmegaConf
import pytest
import torch
from tokenizers import Tokenizer as FastTokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
from verl import DataProto


class Tokenizer:
    pad_token_id = 0

    def batch_decode(self, responses, **kwargs):
        return [f"act-{int(row[0])}" for row in responses]


class Collector(TrajectoryCollector):
    def preprocess_batch(self, gen_batch, obs):
        ids = torch.tensor([[0, index + 1] for index in range(3)])
        return DataProto.from_dict({"input_ids": ids, "attention_mask": (ids != 0).long(), "position_ids": torch.zeros_like(ids)}, non_tensors={"raw_prompt_ids": np.array([np.array([i + 1]) for i in range(3)], dtype=object), "environment_index": np.arange(3)})


class Actor:
    def __init__(self, world_size=1):
        self.world_size = world_size
        self.requested_ids = []

    def generate_sequences(self, prompts):
        ids = prompts.batch["input_ids"]
        self.requested_ids.append(ids[:, -1].tolist())
        response = ids[:, -1:] * 10
        return DataProto.from_dict({"prompts": ids, "responses": response, "input_ids": torch.cat((ids, response), dim=1), "attention_mask": torch.ones((len(ids), 3), dtype=torch.long), "position_ids": torch.zeros((len(ids), 3), dtype=torch.long)}, non_tensors={"generated_id": ids[:, -1].numpy()})


class Environments:
    def __init__(self):
        self.step_number = 0
        self.finish_at = np.array([1, 3, 2])

    def reset(self, kwargs):
        return {"text": ["one", "two", "three"]}, [{}, {}, {}]

    def step(self, actions):
        already_done = self.finish_at <= self.step_number
        assert all(actions[i] in ("<think>Task finished.</think><action>look</action>", f"act-{(i + 1) * 10}") for i in np.flatnonzero(already_done))
        for i in np.flatnonzero(~already_done):
            assert actions[i] == f"act-{(i + 1) * 10}"
        self.step_number += 1
        return {"text": ["one", "two", "three"]}, (self.finish_at == self.step_number).astype(float), self.finish_at <= self.step_number, [{"is_action_valid": True} for _ in range(3)]

    def success_evaluator(self, **kwargs):
        return {"success_rate": np.ones(3)}


@pytest.mark.parametrize("world_size, expected_calls", [(1, [[1, 2, 3], [2, 3], [2]]), (2, [[1, 2, 3, 1], [2, 3], [2, 2]])])
def test_finished_environments_are_not_generated_and_trajectories_stay_aligned(world_size, expected_calls):
    collector = Collector(OmegaConf.create({"env": {"rollout": {"n": 2}, "max_steps": 5, "skip_finished_generation": True}}), Tokenizer(), None)
    actor = Actor(world_size)
    prompts = DataProto.from_dict({"input_ids": torch.ones((3, 1), dtype=torch.long)})
    histories, rewards, lengths, success, traj_ids, tool_calls = collector.vanilla_multi_turn_loop(prompts, actor, Environments())
    assert actor.requested_ids == expected_calls
    assert lengths.tolist() == [1, 3, 2]
    assert rewards.tolist() == [1, 1, 1]
    assert histories[0][0]["uid"] == histories[1][0]["uid"]
    assert histories[1][0]["uid"] != histories[2][0]["uid"]
    for index, history in enumerate(histories):
        active = [step for step in history if step["active_masks"]]
        assert len(active) == lengths[index]
        assert all(int(step["responses"][0]) == (index + 1) * 10 for step in active)
        assert all(step["generated_id"] == index + 1 for step in active)
        assert all(step["traj_uid"] == traj_ids[index] for step in active)
        assert all(step["uid"] == history[0]["uid"] for step in active)
    collected = collector.gather_rollout_data(histories, rewards, lengths, success, traj_ids, tool_calls)
    assert len(collected) == 6
    assert collected.batch["responses"][:, 0].tolist() == [10, 20, 20, 20, 30, 30]


def test_active_generation_rollback_switch_preserves_full_batch_calls():
    collector = Collector(OmegaConf.create({"env": {"rollout": {"n": 1}, "max_steps": 5, "skip_finished_generation": False}}), Tokenizer(), None)
    actor = Actor()
    prompts = DataProto.from_dict({"input_ids": torch.ones((3, 1), dtype=torch.long)})
    _, rewards, lengths, *_ = collector.vanilla_multi_turn_loop(prompts, actor, Environments())
    assert actor.requested_ids == [[1, 2, 3]] * 3
    assert rewards.tolist() == [1, 1, 1]
    assert lengths.tolist() == [1, 3, 2]


def test_text_observation_is_tokenized_once_and_keeps_raw_token_alignment(monkeypatch):
    backend = FastTokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "one": 2, "two": 3, "three": 4}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]")
    tokenizer.chat_template = "{{ messages[0]['content'] }}"
    encode = tokenizer.encode
    calls = []

    def count_encode(*args, **kwargs):
        calls.append(args)
        return encode(*args, **kwargs)

    monkeypatch.setattr(tokenizer, "encode", count_encode)
    config = OmegaConf.create({"data": {"max_prompt_length": 6, "truncation": "error", "return_raw_chat": True}})
    collector = TrajectoryCollector(config, tokenizer, None)
    prompts = DataProto.from_dict({"input_ids": torch.ones((1, 1), dtype=torch.long)}, non_tensors={"raw_prompt": np.array([[{"role": "user", "content": ""}]], dtype=object), "data_source": np.array(["text"])})
    result = collector.preprocess_single_sample(0, prompts, {"text": ["one two three"]})
    assert calls == []
    assert result["raw_prompt_ids"] == [2, 3, 4]
    assert result["input_ids"].tolist() == [1, 1, 1, 2, 3, 4]
    assert result["attention_mask"].tolist() == [0, 0, 0, 1, 1, 1]


@pytest.mark.parametrize("env_name, expected_sizes", [("alfworld/AlfredTWEnv", [3, 2, 1]), ("sokoban", [3, 3, 3])])
def test_automatic_pruning_is_scoped_to_alfworld(env_name, expected_sizes):
    collector = Collector(OmegaConf.create({"env": {"env_name": env_name, "rollout": {"n": 1}, "max_steps": 5, "skip_finished_generation": None}}), Tokenizer(), None)
    actor = Actor()
    prompts = DataProto.from_dict({"input_ids": torch.ones((3, 1), dtype=torch.long)})
    collector.vanilla_multi_turn_loop(prompts, actor, Environments())
    assert [len(request) for request in actor.requested_ids] == expected_sizes
