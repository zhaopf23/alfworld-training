"""CPU regressions for the shared HF rollout used by the single-GPU agent."""

from omegaconf import OmegaConf
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from verl import DataProto
from verl.utils.model import compute_position_id_with_mask
from verl.workers.rollout.hf_rollout import HFRollout


class RecordingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(17)
        self.model = Qwen2ForCausalLM(Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, bos_token_id=1, eos_token_id=96, pad_token_id=0))
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs["input_ids"].clone())
        return self.model.generate(**kwargs)


def make_prompts(lengths=(3, 7), width=12):
    ids = torch.zeros((len(lengths), width), dtype=torch.long)
    mask = torch.zeros_like(ids)
    for row, length in enumerate(lengths):
        ids[row, -length:] = torch.arange(2, length + 2) + row
        mask[row, -length:] = 1
    return DataProto.from_dict({"input_ids": ids, "attention_mask": mask, "position_ids": compute_position_id_with_mask(mask)}, meta_info={"eos_token_id": 96, "pad_token_id": 0, "validate": True})


def config(**overrides):
    settings = dict(do_sample=False, temperature=1.0, response_length=4, n=1, top_p=1.0, top_k=0, trim_prompt_padding=True, micro_batch_size=None, val_kwargs=dict(top_k=0, top_p=1.0, temperature=1.0))
    settings.update(overrides)
    return OmegaConf.create(settings)


@pytest.fixture(autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_qwen_greedy_padding_trim_preserves_training_tensors():
    model = RecordingModel()
    prompts = make_prompts()
    reference = HFRollout(model, config(trim_prompt_padding=False)).generate_sequences(prompts)
    optimized = HFRollout(model, config()).generate_sequences(prompts)
    assert [call.shape[1] for call in model.calls] == [12, 7]
    for key in reference.batch.keys():
        assert torch.equal(reference.batch[key], optimized.batch[key]), key
    assert optimized.batch["input_ids"].shape == (2, 16)
    assert torch.equal(optimized.batch["prompts"], prompts.batch["input_ids"])
    optimized.batch["prompts"].zero_()
    assert prompts.batch["input_ids"].any()


def test_partial_microbatch_never_exceeds_limit():
    model = RecordingModel()
    output = HFRollout(model, config(micro_batch_size=4)).generate_sequences(make_prompts([3] * 10))
    assert [len(call) for call in model.calls] == [4, 4, 2]
    assert len(output) == 10


@pytest.mark.parametrize("limit", [0, -1, "4"])
def test_invalid_microbatch_limit_is_rejected(limit):
    with pytest.raises(ValueError, match="positive integer"):
        HFRollout(RecordingModel(), config(micro_batch_size=limit)).generate_sequences(make_prompts())


def test_multiple_samples_keep_original_prompt_order_and_width():
    model = RecordingModel()
    prompts = make_prompts()
    prompts.meta_info.update(validate=False, do_sample=True)
    output = HFRollout(model, config(do_sample=True, n=2)).generate_sequences(prompts)
    assert output.batch["responses"].shape == (4, 4)
    assert torch.equal(output.batch["prompts"], prompts.batch["input_ids"].repeat_interleave(2, dim=0))
    assert torch.equal(output.batch["position_ids"][:, :12], prompts.batch["position_ids"].repeat_interleave(2, dim=0))


def test_short_response_budget_keeps_fixed_output_width():
    prompts = make_prompts()
    prompts.meta_info["response_length"] = 2
    output = HFRollout(RecordingModel(), config()).generate_sequences(prompts)
    assert output.batch["responses"].shape == (2, 4)
    assert (output.batch["responses"][:, 2:] == 0).all()
    assert (output.batch["attention_mask"][:, -2:] == 0).all()


@pytest.mark.parametrize("training", [True, False])
def test_generation_error_restores_original_model_mode(training, monkeypatch):
    model = RecordingModel().train(training)

    def fail(**kwargs):
        raise RuntimeError("generation failed")

    monkeypatch.setattr(model, "generate", fail)
    with pytest.raises(RuntimeError, match="generation failed"):
        HFRollout(model, config()).generate_sequences(make_prompts())
    assert model.training == training


def test_fully_masked_prompt_is_rejected():
    prompts = make_prompts()
    prompts.batch["attention_mask"][0].zero_()
    with pytest.raises(ValueError, match="fully masked"):
        HFRollout(RecordingModel(), config()).generate_sequences(prompts)
