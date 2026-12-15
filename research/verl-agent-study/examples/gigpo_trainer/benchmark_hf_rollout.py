"""Replay fixed prompts to compare HF padding/cache policy and generation batch sizes.

This measures decoding, not complete PPO training. GPU claims require CUDA;
--tiny --device cpu is only a portable functional check of the benchmark.
"""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

from omegaconf import OmegaConf
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from verl import DataProto
from verl.utils.model import compute_position_id_with_mask
from verl.workers.rollout.hf_rollout import HFRollout


class RecordingModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.prompt_slots = 0

    def generate(self, **kwargs):
        self.prompt_slots += kwargs["input_ids"].numel()
        return self.model.generate(**kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="./work/models/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter")
    parser.add_argument("--prompts", type=Path, help="Saved rollout JSONL with input fields")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--max-prompt-length", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("runs/hf-rollout-benchmark.json"))
    args = parser.parse_args()
    if min(args.samples, args.max_prompt_length, args.max_new_tokens, args.repeats, *args.batch_sizes) < 1 or args.warmup < 0:
        parser.error("sizes/repeats must be positive and warmup must be nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; no GPU benchmark has been run")
    torch.manual_seed(17)
    if args.tiny:
        torch.set_num_threads(1)
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, pad_token_id=0, eos_token_id=96))
        pad_id, eos_id = 0, 96
        ids = torch.zeros((args.samples, args.max_prompt_length), dtype=torch.long)
        for index in range(args.samples):
            length = min(3 + index % 5, args.max_prompt_length)
            ids[index, -length:] = torch.arange(2, length + 2)
        mask = (ids != 0).long()
    else:
        if not args.prompts or not args.prompts.is_file():
            parser.error("--prompts must identify an existing rollout JSONL")
        texts = list(dict.fromkeys(json.loads(line)["input"] for line in args.prompts.read_text().splitlines() if line.strip()))
        if len(texts) < args.samples:
            parser.error("Not enough distinct saved prompts for the requested sample count")
        texts = sorted(texts, key=len, reverse=True)[: args.samples]
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
        encoded = tokenizer(texts, padding="max_length", max_length=args.max_prompt_length, truncation=False, add_special_tokens=False, return_tensors="pt")
        ids, mask = encoded.input_ids, encoded.attention_mask
        if ids.shape[1] > args.max_prompt_length:
            parser.error("Recorded prompts exceed --max-prompt-length; increase it instead of truncating evidence")
        pad_id, eos_id = tokenizer.pad_token_id, tokenizer.eos_token_id
        # The pilot actor stores FP32 parameters and uses BF16 autocast during
        # generation. Match that policy instead of silently timing a BF16 model.
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, attn_implementation="flash_attention_2" if args.device == "cuda" else "sdpa", local_files_only=True)
        if args.adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
    model = RecordingModel(model.to(args.device)).eval()
    prompts = DataProto.from_dict({"input_ids": ids, "attention_mask": mask, "position_ids": compute_position_id_with_mask(mask)}, meta_info={"eos_token_id": eos_id, "pad_token_id": pad_id, "validate": True})
    prompt_hash = hashlib.sha256(ids.numpy().tobytes() + mask.numpy().tobytes()).hexdigest()
    results = []

    def sync():
        if args.device == "cuda":
            torch.cuda.synchronize()

    for size in args.batch_sizes:
        reference = None
        for optimized in [False, True]:
            settings = OmegaConf.create({"do_sample": False, "temperature": 1.0, "response_length": args.max_new_tokens, "n": 1, "top_p": 1.0, "top_k": 0, "trim_prompt_padding": optimized})
            rollout = HFRollout(model, settings)

            def replay():
                pieces = []
                model.prompt_slots = 0
                for start in range(0, len(prompts), size):
                    output = rollout.generate_sequences(prompts[start : start + size].to(args.device))
                    if not optimized and args.device == "cuda":
                        torch.cuda.empty_cache()
                    pieces.append(output.to("cpu"))
                    if not optimized and args.device == "cuda":
                        torch.cuda.empty_cache()
                return DataProto.concat(pieces)

            try:
                if args.device == "cuda":
                    torch.cuda.empty_cache()
                for _ in range(args.warmup):
                    replay()
                sync()
                if args.device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                durations = []
                for _ in range(args.repeats):
                    sync()
                    started = time.perf_counter()
                    output = replay()
                    sync()
                    durations.append(time.perf_counter() - started)
                response = output.batch["responses"]
                if not optimized:
                    reference = response.clone()
                matches = reference is not None and torch.equal(reference, response)
                token_count = int(output.batch["attention_mask"][:, -args.max_new_tokens :].sum())
                elapsed = statistics.median(durations)
                result = {
                    "batch_size": size,
                    "optimized": optimized,
                    "seconds_median": elapsed,
                    "seconds_samples": durations,
                    "generated_tokens": token_count,
                    "tokens_per_second": token_count / elapsed,
                    "model_prompt_slots": model.prompt_slots,
                    "greedy_matches_same_batch_reference": matches,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved() if args.device == "cuda" else None,
                }
                results.append(result)
                print(json.dumps(result), flush=True)
            except torch.cuda.OutOfMemoryError:
                results.append({"batch_size": size, "optimized": optimized, "error": "CUDA out of memory"})
                torch.cuda.empty_cache()
    total_memory = torch.cuda.get_device_properties(0).total_memory if args.device == "cuda" else None
    valid = [r for r in results if r.get("optimized") and r.get("greedy_matches_same_batch_reference") and (total_memory is None or (r["peak_allocated_bytes"] <= 0.90 * total_memory and r["peak_reserved_bytes"] <= 0.95 * total_memory))]
    best = max(valid, key=lambda r: r["tokens_per_second"]) if valid else None
    report = {
        "device": args.device,
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "gpu_total_memory_bytes": total_memory,
        "model": "tiny-random-Qwen2" if args.tiny else args.model,
        "adapter": args.adapter,
        "torch": torch.__version__,
        "samples": args.samples,
        "max_new_tokens": args.max_new_tokens,
        "prompt_sha256": prompt_hash,
        "scope": "HF decode replay; excludes Ray/environment/PPO overhead and does not size training microbatches",
        "reference": "Previous settings: padding retained and allocator cache released per call; a behavioral reference rather than an old-source checkout",
        "recommendation_guard": "Greedy responses match the same-batch reference; peak allocated <=90% and reserved <=95% of CUDA capacity, only for the tested prompt/output sizes",
        "results": results,
        "recommended_generation_batch_size": best["batch_size"] if best and args.device == "cuda" else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
