"""Constrained WebShop actor. All stored transitions are on the host."""
import time

import torch
import torch.distributed as dist

from protocol import LABELS, SAMPLES, TURNS, advantages, candidates, digest, prompt


def distributed():
    return dist.is_available() and dist.is_initialized()


def gather(value):
    if not distributed():
        return [value]
    parts = [None] * dist.get_world_size()
    dist.all_gather_object(parts, value)
    return parts


def synchronize(params):
    if distributed():
        # Some ranks may have no useful trajectories. Still reduce all parameters.
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.div_(dist.get_world_size())
    return float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))


class MemoryPressure(RuntimeError):
    pass


class Memory:
    def __init__(self, device):
        self.device = device
        self.min_free = float("inf")
        self.last = 0.
        if device.type == "cuda":
            free, total = torch.cuda.mem_get_info(device)
            if total < 22 * 2**30 or free < total * .90:
                raise RuntimeError("Need an idle >=24 GB GPU (at least 90% free)")
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("BF16 CUDA GPU required")
            torch.cuda.set_per_process_memory_fraction(.78, device)
            self.check(True)

    def check(self, force=False):
        if self.device.type != "cuda" or (not force and time.monotonic() - self.last < .5):
            return
        self.last = time.monotonic()
        free, total = torch.cuda.mem_get_info(self.device)
        self.min_free = min(self.min_free, free / 2**20)
        if free < max(4 * 2**30, .16 * total) or torch.cuda.max_memory_reserved(self.device) > .74 * total:
            raise MemoryPressure("GPU memory safety margin reached.")

    def stats(self):
        self.check(True)
        if self.device.type != "cuda":
            return {}
        return dict(device=torch.cuda.get_device_name(self.device),
                    min_free_mib=round(self.min_free),
                    peak_alloc_mib=round(torch.cuda.max_memory_allocated(self.device) / 2**20),
                    peak_reserved_mib=round(torch.cuda.max_memory_reserved(self.device) / 2**20))


class Actor:
    def __init__(self, model, tokenizer, device, memory, limit, batch):
        self.model, self.tokenizer, self.device = model, tokenizer, device
        self.memory, self.limit, self.batch = memory, limit, batch
        labels = [tokenizer.encode(c, add_special_tokens=False) for c in LABELS]
        if any(len(v) != 1 for v in labels) or len(set(v[0] for v in labels)) != len(labels):
            raise ValueError("Expected unique single-token option labels")
        self.labels = torch.tensor([v[0] for v in labels], device=device)
        self.params = [p for p in model.parameters() if p.requires_grad]
        if not self.params or any(p.dtype != torch.float32 for p in self.params):
            raise ValueError("Trainable LoRA must be FP32")

    def logits(self, contexts):
        self.memory.check()
        n = max(map(len, contexts))
        if n > self.limit or len(contexts) > self.batch:
            raise ValueError("Unexpected request outside the probed memory envelope")
        ids = torch.tensor([[self.tokenizer.pad_token_id] * (n - len(x)) + list(x)
                            for x in contexts], device=self.device)
        lengths = torch.tensor(list(map(len, contexts)), device=self.device)
        mask = (torch.arange(n, device=self.device)[None, :] >= n - lengths[:, None]).long()
        positions = (mask.cumsum(-1) - 1).clamp_min(0)
        out = self.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                         logits_to_keep=1, use_cache=False)
        return out.logits[:, -1].index_select(-1, self.labels).float()

    def probe(self):
        """Exercise maximum prefill, backward, collectives and Adam states without changing weights."""
        ids = (int(self.labels[0]),) * self.limit
        self.model.eval()
        with torch.no_grad():
            self.logits([ids] * self.batch)
        self.model.train()
        opt = torch.optim.AdamW(self.params, lr=0., foreach=False)
        (-self.logits([ids]).log_softmax(-1)[0, 0]).backward()
        synchronize(self.params)
        opt.step()
        opt.zero_grad(set_to_none=True)
        return self.memory.stats()

    @torch.no_grad()
    def roll(self, client, goals, sampling):
        self.model.eval()
        pages, infos = client.call("reset", goals)
        if [x["goal_id"] for x in infos] != goals:
            raise ValueError("Wrong reset task order")
        episodes = [dict(id=g, steps=[], score=0., done=False, won=False) for g in goals]
        for _ in range(TURNS):
            actions = [""] * len(goals)
            states = {}
            for i, (page, info, e) in enumerate(zip(pages, infos, episodes, strict=True)):
                if e["done"]:
                    continue
                goal = info["instruction"]
                choices, capped = candidates(goal, info["available_actions"])
                history = [t["action"] for t in e["steps"]]
                ids, trimmed = prompt(self.tokenizer, goal, page, history, choices, self.limit)
                anchor = digest([goal, page, choices])
                states[i] = (ids, choices, anchor, trimmed, capped)
            unique = list(dict.fromkeys(row[0] for row in states.values()))
            cache = {}
            for j in range(0, len(unique), self.batch):
                batch = unique[j:j+self.batch]
                cache.update(zip(batch, self.logits(batch).cpu(), strict=True))
            for i, (ids, choices, anchor, trimmed, capped) in states.items():
                logits = cache[ids][:len(choices)]
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Non-finite policy")
                index = int(torch.multinomial(logits.softmax(-1), 1)) if sampling else int(logits.argmax())
                actions[i] = choices[index]
                episodes[i]["steps"].append(dict(ids=ids, n=len(choices), index=index, action=actions[i],
                    anchor=anchor, trimmed=trimmed, capped=capped))
            pages, _, dones, infos = client.call("step", actions)
            for e, done, info in zip(episodes, dones, infos, strict=True):
                score = float(info["task_score"])
                if not 0 <= score <= 1 or info["goal_id"] != e["id"]:
                    raise ValueError("Inconsistent simulator response")
                if done:
                    e.update(done=True, score=score, won=bool(info["won"]))
            if all(dones):
                break
        return episodes

    def gradients(self, episodes):
        # One on-policy update. At theta_old the clipped ratio has derivative grad log pi.
        # Combine identical contexts exactly, preserving 1/G and 1/T normalization.
        merged = {}
        for e in episodes:
            for t in e["steps"]:
                if t["n"] == 1:
                    continue
                key = (t["ids"], t["n"])
                weights, mass = merged.setdefault(key, ([0.] * t["n"], 0.))
                factor = 1 / (len(episodes) * len(e["steps"]))
                weights[t["index"]] += factor * t["adv"]
                merged[key] = weights, mass + factor
        self.model.train()
        kl_total = 0.
        for (ids, n), (weights, mass) in merged.items():
            with torch.no_grad(), self.model.disable_adapter():
                ref = self.logits([ids])[0, :n].log_softmax(-1)
            logp = self.logits([ids])[0, :n].log_softmax(-1)
            kl = (logp.exp() * (logp - ref)).sum()
            loss = -(logp * logp.new_tensor(weights)).sum() + .01 * mass * kl
            loss.backward()
            kl_total += float(kl.detach()) * mass
        return kl_total


def trace(e):
    return dict(id=e["id"], score=e["score"], won=e["won"], done=e["done"],
                actions=[t["action"] for t in e["steps"]],
                trimmed=sum(t["trimmed"] for t in e["steps"]),
                capped=sum(t["capped"] for t in e["steps"]))


def collect(actor, client, goals, method):
    episodes, rows, groups = [], [], []
    for goal in goals:
        group = actor.roll(client, [goal] * SAMPLES, True)
        groups.append(advantages(group, method))
        episodes.extend(group)
        rows.extend(map(trace, group))
    return episodes, rows, groups
