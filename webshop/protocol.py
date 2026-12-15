"""Fixed task lists, visible-page action candidates, and grouped policy advantages."""
import hashlib
import json
import random
import re
import string
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "research/verl-agent-study/agent_system/environments/env_package/webshop"))
from client import WebShopClient, split_cases

GROUPS, SAMPLES, UPDATES, TURNS = 16, 8, 150, 15
LABELS = string.ascii_uppercase
POINTS = (0, 5, 10, 25, 50, 75, 100, 125, 150)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def manifest(catalog, profile, seed):
    train = split_cases(catalog, profile, "train")
    dev = split_cases(catalog, profile, "dev")
    if set(x["goal_id"] for x in train) & set(x["goal_id"] for x in dev):
        raise ValueError("Train/dev overlap")
    if len(train) < GROUPS or len(dev) < 32:
        raise ValueError("Need at least 16 training and 32 development goals")
    rng = random.Random(seed)
    # A shuffled pass before reuse, with distinct tasks also at epoch boundaries.
    ids = [x["goal_id"] for x in train]
    remaining, schedule = [], []
    for _ in range(UPDATES):
        if len(remaining) < GROUPS:
            head = set(remaining)
            fresh = [i for i in ids if i not in head]
            repeat = sorted(head)
            rng.shuffle(fresh)
            rng.shuffle(repeat)
            remaining.extend(fresh + repeat)
        schedule.append(remaining[:GROUPS])
        remaining = remaining[GROUPS:]
    dev_ids = [x["goal_id"] for x in dev]
    random.Random(1701).shuffle(dev_ids)
    return dict(catalog=catalog["sha256"], profile=profile, seed=seed, train=schedule,
                dev=dev_ids[:128], available_dev=len(dev))


def candidates(goal, available):
    """Never read the target ASIN, product metadata, reward or hidden attributes."""
    choices = []
    if available["has_search_bar"]:
        query = re.split(r"price lower than|less than \$|under \$", goal.lower())[0]
        words = re.findall(r"[a-z0-9]+", query)
        keep = [w for w in words if w not in {
            "i", "want", "need", "a", "an", "the", "to", "buy", "find", "me", "and",
            "with", "for", "is", "of", "am", "looking", "please", "that", "it", "has",
        }] or words or ["product"]
        for part in (keep[:18], keep[:6], keep[-6:], keep[:3], keep[-3:]):
            choices.append("search[" + " ".join(part) + "]")
    clicks = [str(v) for v in available["clickables"] if v and str(v).lower() != "search"]
    # Keep purchase, navigation and literally mentioned options on very long option pages.
    if len(choices) + len(clicks) > len(LABELS):
        clicks.sort(key=lambda v: not (v.lower() in goal.lower() or v.lower() in {
            "buy now", "back to search", "next >", "< prev",
        }))
    choices.extend(f"click[{v}]" for v in clicks)
    options = list(dict.fromkeys(choices))
    if not options:
        raise ValueError("Empty WebShop action space")
    return options[:len(LABELS)], len(options) > len(LABELS)


def prompt(tokenizer, goal, obs, history, options, limit):
    menu = "\n".join(f"{key}. {value}" for key, value in zip(LABELS, options))
    head = ("Choose the next shopping action. Match the request, select needed options, "
            "then Buy Now. Reply with one letter.\nRequest: " + goal +
            "\nRecent actions: " + " | ".join(history[-2:]) + "\nPage: ")
    tail = "\nActions:\n" + menu + "\nLetter:"
    def encode(page):
        return tokenizer.apply_chat_template([dict(role="user", content=head + page + tail)],
                                             tokenize=True, add_generation_prompt=True,
                                             return_dict=False)
    tokens = list(encode(obs))
    if len(tokens) <= limit:
        return tuple(tokens), False
    # Only trim page text. Never silently lose the goal or an action label.
    room = limit - len(encode("")) - 8
    if room < 32:
        raise ValueError("Goal and menu exceed prompt budget. Inspect the case before continuing.")
    page = tokenizer.encode(obs, add_special_tokens=False)[:room]
    tokens = list(encode(tokenizer.decode(page)))
    if len(tokens) > limit:
        raise ValueError("Page could not be safely trimmed")
    return tuple(tokens), True


def advantages(episodes, method):
    """Mean-only episode advantage, optional discounted return at the same observed state."""
    scores = [e["score"] for e in episodes]
    center = mean(scores)
    anchors = defaultdict(list)
    for idx, episode in enumerate(episodes):
        future = episode["score"]
        for t in reversed(episode["steps"]):
            t["adv"] = episode["score"] - center
            anchors[t["anchor"]].append((idx, t, future))
            future *= .95
    hits = 0
    for entries in anchors.values():
        if len({idx for idx, _, _ in entries}) < 2:
            continue
        hits += len(entries)
        if method == "gigpo":
            baseline = mean(r for _, _, r in entries)
            for _, t, ret in entries:
                t["adv"] += ret - baseline
    return dict(mixed=int(max(scores) - min(scores) > 1e-6), anchor_hits=hits,
                unique_paths=len({tuple(t["action"] for t in e["steps"]) for e in episodes}))


def summarize(rows):
    n = len(rows)
    return dict(games=n, won=sum(r["won"] for r in rows),
                success_rate=mean(int(r["won"]) for r in rows),
                mean_task_score=mean(r["score"] for r in rows),
                buy_rate=mean(int(r["done"]) for r in rows),
                mean_turns=mean(len(r["actions"]) for r in rows))


def paired(base, current):
    if [r["id"] for r in base] != [r["id"] for r in current] or not base:
        raise ValueError("Paired evaluation requires the same nonempty ordered dev cases")
    rng = random.Random(17)
    deltas = [c["score"] - b["score"] for b, c in zip(base, current)]
    samples = sorted(sum(rng.choices(deltas, k=len(deltas))) / len(deltas) for _ in range(2000))
    return dict(delta_score=mean(deltas), low95=samples[49], high95=samples[1949],
                delta_wins=sum(int(c["won"]) - int(b["won"]) for b, c in zip(base, current)))
