"""Run the frozen factual, retrieval and full-game arms of the paired ALFWorld study."""

import argparse
import hashlib
import json
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

from agent_system.environments.env_package.alfworld.replay_data import file_sha256, write_json
from agent_system.environments.env_package.alfworld.training_tasks import checked_game, picked_target
from examples.gigpo_trainer.alfworld_attribution import ReplayGame, restore

SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
MARKER = "Now it's your turn to take an action."
LABELS = {"YES", "NO", "UNKNOWN"}


@lru_cache(maxsize=48)
def read(path):
    return json.loads(Path(path).read_text())


def chat(content):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def logged_case(root, case):
    episode = next(
        x for x in read(root / case["trace"])["episodes"] if x["trajectory_id"] == case["trajectory_id"]
    )
    lines = (root / case["rollout"]).read_text().splitlines()
    raw = json.loads(lines[case["rollout_line"] - 1])["input"]
    if hashlib.sha256(raw.encode()).hexdigest() != case["logged_prompt_sha256"]:
        raise ValueError("Archived prompt checksum differs")
    prefix = f"system\n{SYSTEM}\nuser\n"
    if not raw.startswith(prefix) or not raw.endswith("\nassistant\n") or case["visible_evidence"] not in raw:
        raise ValueError("Archived chat format or evidence differs")
    return episode, raw.removeprefix(prefix).removesuffix("\nassistant\n")


def question_prompt(body, question):
    context, sep, _ = body.partition(MARKER)
    if not sep:
        raise ValueError("Missing action instruction")
    return (
        context
        + f"Question: {question}\nAnswer using only the observations and history in this input. "
        + ("If this evidence is insufficient, answer UNKNOWN. Return exactly one of YES, NO, or UNKNOWN.")
    )


def decision_prompt(body, question, label):
    if label not in LABELS or body.count(MARKER) != 1:
        raise ValueError("Unexpected label or action template")
    return body.replace(MARKER, f"State question: {question}\nState judgment: {label}\n\n{MARKER}")


class ModelPolicy:
    def __init__(self, model_dir, adapter, device, *, bf16=False, prompt_limit=2048, truncate=False):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device
        self.prompt_limit = prompt_limit
        self.truncate = truncate
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, padding_side="left", local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=torch.bfloat16 if bf16 else torch.float32, local_files_only=True
        )
        if truncate:
            self.tokenizer.truncation_side = "left"
        if adapter is not None:
            base = PeftModel.from_pretrained(base, adapter, local_files_only=True)
        self.model = base.to(device).eval()

    def generate(self, bodies, seeds=None, limit=256):
        torch = self.torch
        texts = [
            self.tokenizer.apply_chat_template(chat(b), tokenize=False, add_generation_prompt=True)
            for b in bodies
        ]
        encode = {"truncation": True, "max_length": self.prompt_limit} if self.truncate else {}
        inputs = self.tokenizer(
            texts, padding=True, add_special_tokens=False, return_tensors="pt", **encode,
        ).to(self.device)
        width = inputs.input_ids.shape[1]
        if width > self.prompt_limit:
            raise ValueError(f"Prompt length {width} exceeds {self.prompt_limit}")
        processors = []
        if seeds is not None:
            # A private random stream for each row keeps EOS in another branch from shifting its draws.
            generators = [torch.Generator(device=self.device).manual_seed(s) for s in seeds]

            def sample_each_row(input_ids, scores):
                probabilities = scores.float().softmax(dim=-1)
                chosen = [
                    torch.multinomial(row, 1, generator=g)
                    for row, g in zip(probabilities, generators, strict=True)
                ]
                return torch.full_like(scores, -float("inf")).scatter_(1, torch.stack(chosen), 0)

            processors.append(sample_each_row)
        with torch.inference_mode(), torch.autocast(
            self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"
        ):
            outputs = self.model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                max_new_tokens=limit,
                temperature=None,
                top_k=None,
                top_p=None,
                logits_processor=processors,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.batch_decode(outputs[:, width:], skip_special_tokens=True)


def play(games, policy, cap, seeds=None, first=None):
    histories = [[] for _ in games]
    for turn in range(cap):
        active = [i for i, game in enumerate(games) if not game.state["done"]]
        if not active:
            break
        prompts = [first[i] if turn == 0 and first is not None else games[i].prompt for i in active]
        turn_seeds = None if seeds is None else [seeds[i] + turn * 10000 for i in active]
        for i, output in zip(active, policy.generate(prompts, turn_seeds), strict=True):
            histories[i].append(games[i].advance(response=output))
    return histories


def progress(initial, events, target, endpoint):
    before = initial
    for event in events:
        after = event["after"]
        if endpoint == "won" and after["won"]:
            return True
        if endpoint == "pick" and picked_target(target, event["action"], before, after):
            return True
        if (
            endpoint == "clean"
            and before["facts_sha256"] != after["facts_sha256"]
            and event["action"] in before["admissible_commands"]
            and after["observation"].startswith(f"You clean the {target} ")
        ):
            return True
        before = after
    return False


def fact_result(case, data, corpus, policy, seeds, qa_only):
    episode, body = logged_case(corpus, case)
    path = checked_game(data, case, "train")
    answer = policy.generate([question_prompt(body, case["question"])], limit=24)[0]
    label = answer.strip().upper()
    row = {
        "case": case["trajectory_id"],
        "game_id": case["game_id"],
        "truth": case["truth"],
        "answer": answer,
        "label": label if label in LABELS else None,
        "pairs": [],
    }
    if qa_only or label not in LABELS:
        return row
    labels = [label, case["truth"]]
    for seed in seeds:
        with ExitStack() as stack:
            games = [stack.enter_context(ReplayGame(path)) for _ in labels]
            for game in games:
                restore(game, episode["initial"], episode["steps"][: case["turn"] - 1])
                if game.state["facts_sha256"] != case["state_sha256"] or game.prompt != body:
                    raise ValueError("Action history or starting state differs")
            first = [decision_prompt(body, case["question"], field) for field in labels]
            before = games[0].state
            events = play(games, policy, 3, [seed, seed], first)
            hits = [progress(before, branch, case["target_class"], case["endpoint"]) for branch in events]
            if labels[0] == labels[1] and events[0][0]["action"] != events[1][0]["action"]:
                raise ValueError("Identical paired inputs yielded different first actions")
            row["pairs"].append(
                {"seed": seed, "prompts": first, "A": events[0], "B": events[1], "hits": hits}
            )
    return row


def retrieval_result(case, episode, data, policy, seeds):
    path = checked_game(data, case, "valid_seen")
    target = Path(case["game_id"]).parts[-3].split("-")[1].lower()
    pairs = []
    for seed in seeds:
        with ExitStack() as stack:
            games = [stack.enter_context(ReplayGame(path)) for _ in range(2)]
            for game, arm in zip(games, ["model", "expert"]):
                restore(game, episode["initial"], [])
                for action in case[arm + "_prefix"]:
                    game.advance(action=action)
                if game.state["facts_sha256"] != case[arm + "_state_sha256"]:
                    raise ValueError("Retrieval prefix state differs")
            starts = [g.state for g in games]
            traces = play(games, policy, 10, [seed, seed])
            available = [
                any(
                    any(cmd.startswith(f"take {target} ") for cmd in state["admissible_commands"])
                    for state in [start] + [e["after"] for e in events]
                )
                for start, events in zip(starts, traces)
            ]
            pairs.append(
                {
                    "seed": seed,
                    "A": traces[0],
                    "B": traces[1],
                    "available": available,
                    "picks": [progress(s, h, target, "pick") for s, h in zip(starts, traces)],
                    "hits": [g.state["won"] for g in games],
                }
            )
    return {"game_id": case["game_id"], "pairs": pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["facts", "qa", "retrieval", "development", "historical"])
    for key in ("cases", "schedule", "data", "corpus", "model", "adapter", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    manifest = read(args.cases)
    previous = {x["game_id"]: x for x in read(args.corpus / manifest["retrieval_trace"])["episodes"]}
    adapter_sha = file_sha256(args.adapter / "adapter_model.safetensors")
    identity = {
        "phase": args.phase,
        "adapter": adapter_sha,
        "base": str(args.model.resolve()),
        "cases": file_sha256(args.cases),
        "schedule": file_sha256(args.schedule),
        "device": args.device,
        "protocol": file_sha256(__file__),
    }
    output = args.output / args.phase
    output.mkdir(exist_ok=True, parents=True)
    marker = output / "settings.json"
    if marker.exists() and read(marker) != identity:
        raise ValueError("Use a different output directory for a different protocol or model")
    write_json(marker, identity)
    policy = ModelPolicy(args.model, args.adapter, args.device)
    seeds = manifest["paired_action_seeds"]
    if args.phase == "development":
        cases = read(args.schedule)["development"]
    elif args.phase == "historical":
        cases = list(previous.values())
    else:
        cases = manifest["retrieval_cases" if args.phase == "retrieval" else "fact_cases"]
    rows = []
    for start in range(0, len(cases), 8):
        pending = []
        for i in range(start, min(start + 8, len(cases))):
            dest = output / f"case-{i + 1:02d}.json"
            if dest.is_file():
                row = read(dest)
                if row["game_id"] != cases[i]["game_id"]:
                    raise ValueError("Mismatched saved case")
                rows.append(row)
            else:
                pending.append((dest, cases[i]))
        if args.phase in ("development", "historical") and pending:
            with ExitStack() as stack:
                games = [
                    stack.enter_context(ReplayGame(checked_game(args.data, c, "valid_seen")))
                    for _, c in pending
                ]
                for game, (_, c) in zip(games, pending):
                    expected = c.get("initial_state_sha256") or c["initial"]["facts_sha256"]
                    if game.state["facts_sha256"] != expected:
                        raise ValueError("Full-game opening differs")
                starts = [g.state for g in games]
                histories = play(games, policy, 30)
                for (dest, c), game, initial, events in zip(pending, games, starts, histories, strict=True):
                    row = {
                        "game_id": c["game_id"],
                        "initial": initial,
                        "steps": events,
                        "won": game.state["won"],
                    }
                    write_json(dest, row)
                    rows.append(row)
        else:
            for dest, c in pending:
                if args.phase == "retrieval":
                    row = retrieval_result(c, previous[c["game_id"]], args.data, policy, seeds)
                else:
                    row = fact_result(c, args.data, args.corpus, policy, seeds, args.phase == "qa")
                write_json(dest, row)
                rows.append(row)
    pairs = [p for row in rows for p in row.get("pairs", [])]
    counts = Counter(tuple(p["hits"]) for p in pairs)
    summary = {
        "cases": len(rows),
        "wins": sum(bool(r.get("won")) for r in rows),
        "pairs": len(pairs),
        "A_only": counts[True, False],
        "B_only": counts[False, True],
        "both": counts[True, True],
        "neither": counts[False, False],
        "answers": dict(Counter(str(r["label"]) for r in rows if "label" in r)),
        "correct": sum(r["label"] == r["truth"] for r in rows if "label" in r),
    }
    if args.phase in ("facts", "retrieval"):
        summary["paired_difference"] = (
            (counts[False, True] - counts[True, False]) / len(pairs) if pairs else None
        )
        summary["by_seed"] = {}
        for seed in seeds:
            subset = [p for p in pairs if p["seed"] == seed]
            summary["by_seed"][str(seed)] = {
                "pairs": len(subset),
                "A_only": sum(p["hits"] == [True, False] for p in subset),
                "B_only": sum(p["hits"] == [False, True] for p in subset),
                "first_action_changed": sum(p["A"][0]["action"] != p["B"][0]["action"] for p in subset),
            }
        if args.phase == "facts":
            summary["format_valid"] = sum(r["label"] is not None for r in rows)
            summary["opposite"] = sum(r["label"] in {"YES", "NO"} and r["label"] != r["truth"] for r in rows)
        else:
            for metric in ("available", "picks", "hits"):
                summary[metric] = [sum(p[metric][arm] for p in pairs) for arm in range(2)]
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
