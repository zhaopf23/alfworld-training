"""Single-node WebShop LoRA training. Run from repository root via webshop/run.sh."""
import argparse
import csv
import fcntl
import io
import json
import math
import os
import re
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer

from policy import Actor, Memory, MemoryPressure, collect, distributed, gather, synchronize, trace
from protocol import (GROUPS, POINTS, SAMPLES, UPDATES, WebShopClient, digest, manifest,
                      paired, summarize)
from experiment import WORK, model_sha256, resolve_model, sha256_file


def atomic(path, value):
    tmp = path.with_suffix(path.suffix + ".pending")
    tmp.write_text(value)
    tmp.replace(path)


def write(path, obj):
    atomic(path, json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def read(path):
    return json.loads(path.read_text())


def barrier():
    if distributed():
        dist.barrier()


def save(folder, step, actor, opt, signature):
    root = folder / "checkpoints"
    root.mkdir(exist_ok=True)
    pending = Path(tempfile.mkdtemp(dir=root, prefix=".pending-"))
    actor.model.save_pretrained(pending, safe_serialization=True, save_embedding_layers=False)
    torch.save(dict(step=step, signature=signature, optimizer=opt.state_dict(),
                    adapter=get_peft_model_state_dict(actor.model, save_embedding_layers=False)),
               pending / "resume.pt")
    final = root / f"step-{step:03d}"
    pending.rename(final)
    # Preserve all adapters and the two latest complete resumable states.
    for old in sorted(root.glob("step-*/resume.pt"))[:-2]:
        old.unlink()


def restore(folder, actor, opt, signature):
    paths = sorted((folder / "checkpoints").glob("step-*/resume.pt"))
    if not paths:
        return 0
    state = torch.load(paths[-1], map_location="cpu", weights_only=True)
    if state["signature"] != signature or paths[-1].parent.name != f"step-{state['step']:03d}":
        raise ValueError("Incompatible checkpoint")
    params = get_peft_model_state_dict(actor.model, save_embedding_layers=False)
    if params.keys() != state["adapter"].keys():
        raise ValueError("LoRA parameter mismatch")
    set_peft_model_state_dict(actor.model, state["adapter"])
    opt.load_state_dict(state["optimizer"])
    return state["step"]


def evaluate(folder, step, actor, client, dev, rank, world, config):
    path = folder / f"dev-{step:03d}.json"
    if path.exists():
        return read(path)["summary"]
    rows = []
    local = dev[rank::world]
    for j in range(0, len(local), SAMPLES):
        rows.extend(map(trace, actor.roll(client, local[j:j+SAMPLES], False)))
    ordered = {r["id"]: r for part in gather(rows) for r in part}
    rows = [ordered[g] for g in dev]
    base = read(folder / "dev-000.json")["rows"] if step else rows
    summary = dict(step=step, **summarize(rows), **paired(base, rows))
    if rank == 0:
        adapter = folder / "checkpoints" / f"step-{step:03d}" / "adapter_model.safetensors"
        metadata = dict(method=config["method"], seed=config["seed"], profile=config["profile"],
                        base_sha256=config["base"], schedule_sha256=config["schedule"],
                        dev_sha256=digest(dev), adapter_sha256=sha256_file(adapter) if step else "")
        write(path, dict(summary=summary, rows=rows, metadata=metadata))
        print("dev", summary, flush=True)
    barrier()
    return summary


def curve(folder):
    reports = [read(p) for p in sorted(folder.glob("dev-???.json"))]
    stream = io.StringIO()
    data = [dict(**r["summary"], **r["metadata"]) for r in reports]
    writer = csv.DictWriter(stream, fieldnames=data[0].keys())
    writer.writeheader()
    writer.writerows(data)
    atomic(folder / "learning-curve.csv", stream.getvalue())


def update(folder, step, actor, opt, client, goals, method, rank, world, seed):
    start = time.monotonic()
    torch.manual_seed(seed + step * 1009 + rank)
    opt.zero_grad(set_to_none=True)
    episodes, rows, groups = collect(actor, client, goals[rank::world], method)
    sampled = time.monotonic()
    batch = gather((rows, groups))
    rows = [r for part, _ in batch for r in part]
    groups = [g for _, part in batch for g in part]
    mixed = sum(g["mixed"] for g in groups)
    turns = sum(len(r["actions"]) for r in rows)
    metrics = dict(step=step, **summarize(rows), mixed_groups=mixed,
                   mixed_fraction=mixed / GROUPS, unique_paths=sum(g["unique_paths"] for g in groups),
                   anchor_fraction=sum(g["anchor_hits"] for g in groups) / turns,
                   page_trim_fraction=sum(r["trimmed"] for r in rows) / turns,
                   menu_cap_fraction=sum(r["capped"] for r in rows) / turns)
    if (len(rows) != GROUPS * SAMPLES or {r["id"] for r in rows} != set(goals)
            or mixed < 2 or metrics["page_trim_fraction"] > .25):
        if not rank:
            write(folder / f"rejected-{step:03d}.json", dict(metrics=metrics, rows=rows))
        barrier()
        raise RuntimeError(f"Insufficient task variation, incomplete rollout or excessive clipping: {metrics}")
    kl = sum(gather(actor.gradients(episodes))) / world
    norm = synchronize(actor.params)
    if not 0 < norm or not math.isfinite(kl) or kl > .25:
        raise RuntimeError(f"Check gradient or policy drift: norm={norm}, KL={kl}")
    actor.memory.check(True)
    opt.step()
    if not torch.stack([p.detach().isfinite().all() for p in actor.params]).all().item():
        raise FloatingPointError("Non-finite weights. Resume from last good checkpoint.")
    gpu = gather(actor.memory.stats())
    metrics.update(grad_norm=norm, kl=kl, devices=gpu,
                   rollout_seconds=round(sampled-start, 2), seconds=round(time.monotonic()-start, 2))
    if not rank:
        write(folder / f"rollout-{step:03d}.json", dict(metrics=metrics, rows=rows))
        print("train", metrics, flush=True)
    return metrics


def check_progress(folder, step):
    if step < 5:
        return
    recent = [read(folder / f"rollout-{i:03d}.json")["metrics"] for i in range(step-4, step+1)]
    if sum(r["mixed_groups"] for r in recent) < 5 * 4:
        raise RuntimeError("Recent mean <4/16 mixed groups. Review rollouts before a new run.")
    if step == 5:
        seconds = sorted(r["seconds"] for r in recent)[2]
        print(f"Median {seconds:.1f}s/update. Remaining train only: {(UPDATES-step)*seconds/3600:.2f} h",
              flush=True)
    if step == 50:
        results = [read(folder / f"dev-{i:03d}.json")["summary"] for i in (10, 25, 50)]
        if all(r["delta_score"] <= 0 and r["delta_wins"] <= 0 for r in results):
            raise RuntimeError("No gain vs base through step 50. Stop and diagnose before spending more.")


def run(folder, actor, client, config, schedule, target, rank, world):
    signature = digest(config)
    if not rank:
        if (folder / "config.json").exists():
            if read(folder / "config.json") != config or read(folder / "manifest.json") != schedule:
                raise ValueError("Run inputs changed. Use a fresh run name.")
        else:
            if list(folder.glob("checkpoints/step-*")):
                raise RuntimeError("Orphaned checkpoints")
            write(folder / "manifest.json", schedule)
            write(folder / "config.json", config)
    barrier()
    if len(set(gather(signature))) != 1:
        raise RuntimeError("Mismatched rank configurations")
    opt = torch.optim.AdamW(actor.params, lr=1e-5, weight_decay=0., foreach=False)
    step = restore(folder, actor, opt, signature)
    print(f"rank {rank} restored step {step}, target {target}", flush=True)
    if len(set(gather(step))) != 1:
        raise RuntimeError("Ranks resumed different steps")
    if step == 0 and target > 5:
        raise ValueError("First calibrate to step 5 and inspect the records")
    while True:
        if step in POINTS:
            evaluate(folder, step, actor, client, schedule["dev"], rank, world, config)
            if not rank:
                curve(folder)
            barrier()
        if step % 5 == 0:
            if not rank:
                records = [read(folder / f"rollout-{i:03d}.json")["metrics"] for i in range(1, step+1)]
                atomic(folder / "train-metrics.jsonl", "".join(json.dumps(r)+"\n" for r in records))
                check_progress(folder, step)
            barrier()
        if step >= target:
            break
        step += 1
        update(folder, step, actor, opt, client, schedule["train"][step-1],
               config["method"], rank, world, config["seed"])
        if not rank and (step <= 5 or step % 5 == 0 or step == target):
            save(folder, step, actor, opt, signature)
        barrier()


def load_actor(model_path, device, memory, limit, batch, seed):
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=16,
        lora_dropout=0., target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
            if distributed():
                dist.broadcast(p.data, 0)
    return Actor(model, tokenizer, device, memory, limit, batch)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--method", choices=["grpo", "gigpo"], required=True)
    p.add_argument("--target", type=int, default=5)
    p.add_argument("--profile", choices=["small", "full"], default="small")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--batch", type=int, choices=(1, 2), default=2)
    p.add_argument("--limit", type=int, choices=(2048, 1024, 512), default=2048)
    p.add_argument("--probe-only", action="store_true")
    args = p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", args.name) or args.target not in range(5, 151, 5):
        p.error("Use a simple run name and a multiple of 5 from 5 to 150")
    rank, world = int(os.getenv("LOCAL_RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    if world not in (1, 2) or torch.cuda.device_count() != world or int(os.getenv("RANK", 0)) != rank:
        raise RuntimeError("Require one node with exactly one or two visible CUDA GPUs, one rank per card")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    memory = Memory(device)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(minutes=45))
    folder = WORK / "webshop-runs" / args.name / args.method
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / ".lock").open("a")
    if not rank:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    barrier()
    path = resolve_model("1.5b", os.getenv("MODEL_PATH_1_5B") or None)
    limit, batch = args.limit, args.batch
    actor = load_actor(path, device, memory, limit, batch, args.seed)
    stats = gather(actor.probe())
    if not rank:
        print("memory probe", stats, flush=True)
        write(folder / "probe.json", stats)
    if args.probe_only:
        return
    fingerprint = model_sha256(path)
    with WebShopClient(args.profile, SAMPLES) as client:
        schedule = manifest(client.catalog, args.profile, args.seed)
        config = dict(method=args.method, seed=args.seed, profile=args.profile,
                      base=fingerprint, schedule=digest(schedule), limit=limit, batch=batch,
                      world=world, groups=GROUPS, samples=SAMPLES, torch=str(torch.__version__),
                      code={f: sha256_file(Path(__file__).with_name(f))
                            for f in ("train.py", "protocol.py", "policy.py")})
        run(folder, actor, client, config, schedule, args.target, rank, world)


if __name__ == "__main__":
    try:
        main()
    except (torch.cuda.OutOfMemoryError, MemoryPressure) as exc:
        if os.getenv("SHOP_OOM_MARKER"):
            Path(os.environ["SHOP_OOM_MARKER"]).touch()
        raise SystemExit(f"CUDA memory guard: {exc}")
    finally:
        if distributed():
            dist.destroy_process_group()
