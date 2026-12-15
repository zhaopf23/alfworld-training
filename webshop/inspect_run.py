"""Read-only operational checks. Run without CUDA."""
import argparse
import json
import re
from collections import Counter
from statistics import mean, median

from protocol import (SAMPLES, WebShopClient, candidates, digest, manifest,
                      paired, summarize)
from experiment import WORK, sha256_file


def read(p):
    return json.loads(p.read_text())


def preflight(profile):
    with WebShopClient(profile, SAMPLES) as client:
        schedule = manifest(client.catalog, profile, 17)
        print("catalog", schedule["catalog"], "schedule", digest(schedule),
              "dev", len(schedule["dev"]), "unique training goals", len(set(sum(schedule["train"], []))))
        # Probe retrieval and a purchase with visible actions, outside training and development.
        for goal in schedule["train"][0]:
            pages, infos = client.call("reset", [goal] * SAMPLES)
            if len(set(pages)) != 1 or any(i["goal_id"] != goal for i in infos):
                raise ValueError("Reset mismatch")
            choices, _ = candidates(infos[0]["instruction"], infos[0]["available_actions"])
            query = next(a for a in choices if a.startswith("search["))
            _, _, _, infos = client.call("step", [query] * SAMPLES)
            links = [v for v in infos[0]["available_actions"]["clickables"]
                     if re.fullmatch("[a-zA-Z0-9]{10}", v)]
            if not links:
                continue
            _, _, _, infos = client.call("step", [f"click[{links[0]}]"] * SAMPLES)
            if not all("buy now" in info["available_actions"]["clickables"] for info in infos):
                continue
            _, _, ended, infos = client.call("step", ["click[buy now]"] * SAMPLES)
            scores = [i["task_score"] for i in infos]
            if not all(ended) or len(set(scores)) != 1 or not 0 <= scores[0] <= 1:
                raise ValueError("Purchase replay mismatch")
            print("PASS: 8 identical train-only sessions, search, item and buy", goal, scores[0])
            return
        raise RuntimeError("No item reached. Inspect index, queries, clickables and WebShop data.")


def audit(folder, step):
    config = read(folder / "config.json")
    tasks = read(folder / "manifest.json")
    if digest(tasks) != config["schedule"]:
        raise ValueError("Manifest mismatch")
    stats = []
    for i in range(1, step + 1):
        report = read(folder / f"rollout-{i:03d}.json")
        expected = Counter({g: SAMPLES for g in tasks["train"][i-1]})
        if Counter(r["id"] for r in report["rows"]) != expected:
            raise ValueError(f"Bad group sizes at {i}")
        stats.append(report["metrics"])
    recent = stats[-5:]
    elapsed = median(row["seconds"] for row in recent)
    print(folder.name, step, "median seconds", elapsed, "remaining train hours",
          round(elapsed * (150-step) / 3600, 2))
    print("last five means", {k: round(mean(r[k] for r in recent), 5) for k in
        ("mixed_groups", "unique_paths", "buy_rate", "mean_task_score", "success_rate",
         "kl", "grad_norm", "page_trim_fraction", "menu_cap_fraction")})
    for rank in range(config["world"]):
        devices = [r["devices"][rank] for r in stats]
        print("rank", rank, "peak reserved MiB", max(d["peak_reserved_mib"] for d in devices),
              "min free MiB", min(d["min_free_mib"] for d in devices))
    dev = read(folder / f"dev-{step:03d}.json")
    meta = dev["metadata"]
    if (meta["schedule_sha256"] != config["schedule"] or meta["base_sha256"] != config["base"]
            or [r["id"] for r in dev["rows"]] != tasks["dev"]
            or sha256_file(folder / "checkpoints" / f"step-{step:03d}" / "adapter_model.safetensors")
            != meta["adapter_sha256"]):
        raise ValueError("Development inputs or adapter hash mismatch")
    base = read(folder / "dev-000.json")["rows"]
    print("dev", summarize(dev["rows"]), "vs base", paired(base, dev["rows"]))
    return {k: v for k, v in config.items() if k != "method"}, base, dev["rows"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sim", choices=["small", "full"])
    p.add_argument("--name")
    p.add_argument("--method", choices=["grpo", "gigpo", "both"], default="both")
    p.add_argument("--step", type=int, default=5)
    args = p.parse_args()
    if args.sim:
        return preflight(args.sim)
    if not args.name:
        p.error("Supply --sim or --name")
    base_dir = WORK / "webshop-runs"
    state = base_dir / f"{args.name}.tier.json"
    root = base_dir / (read(state)["directory"] if state.exists() else args.name)
    print("Checking", root)
    if args.method != "both":
        audit(root / args.method, args.step)
        return
    a, base, grpo = audit(root / "grpo", args.step)
    b, other, gigpo = audit(root / "gigpo", args.step)
    if a != b or base != other:
        raise ValueError("Configurations or base decisions differ. Investigate before comparing.")
    print("GiGPO minus GRPO", paired(grpo, gigpo))


if __name__ == "__main__":
    main()
