"""Vectorized WebShop environment with deterministic, replayable root tasks."""

import json
import random
from pathlib import Path

from .client import WebShopClient, split_cases


class WebshopEnvs:
    def __init__(self, seed, env_num, group_n, profile, is_train, manifest, first_iteration=1):
        self.seed = seed
        self.env_num = env_num
        self.group_n = group_n
        self.num_processes = env_num * group_n
        self.profile = profile
        self.split = "train" if is_train else "dev"
        self.rounds = None
        if first_iteration < 1 or (first_iteration != 1 and not manifest):
            raise ValueError("A continued WebShop iteration requires a training manifest")
        self.index = first_iteration - 1
        self.manifest = manifest
        self.client = None
        self.rng = random.Random(seed)

    def initialize(self):
        self.client = WebShopClient(self.profile, self.num_processes)
        self.cases = split_cases(self.client.catalog, self.profile, self.split)
        if self.manifest:
            schedule = json.loads(Path(self.manifest).read_text())
            if (
                self.split != "train"
                or schedule["environment"] != "webshop"
                or schedule["profile"] != self.profile
                or schedule["seed"] != self.seed
                or schedule["catalog_sha256"] != self.client.catalog["sha256"]
            ):
                raise ValueError("WebShop schedule does not match the runtime catalog, profile or seed")
            by_id = {case["goal_id"]: case for case in self.cases}
            self.rounds = []
            for step, row in enumerate(schedule["training_schedule"], 1):
                cases = row["games"]
                ids = [case["goal_id"] for case in cases]
                if (
                    row["iteration"] != step
                    or len(set(ids)) != self.env_num
                    or len(ids) != self.env_num
                    or any(by_id.get(case["goal_id"]) != case for case in cases)
                ):
                    raise ValueError(f"Invalid WebShop schedule at iteration {step}")
                self.rounds.append(cases)

    def reset(self):
        if self.client is None:
            self.initialize()
        if self.rounds is None:
            goals = self.rng.sample(self.cases, self.env_num)
        else:
            if self.index >= len(self.rounds):
                raise ValueError("The WebShop training schedule has no further updates")
            goals = self.rounds[self.index]
        ids = [case["goal_id"] for case in goals for _ in range(self.group_n)]
        observations, infos = self.client.call("reset", ids)
        expected = [case["goal_sha256"] for case in goals for _ in range(self.group_n)]
        if [info["goal_sha256"] for info in infos] != expected:
            raise ValueError("WebShop reset did not match the scheduled tasks")
        self.index += 1
        return observations, infos

    def step(self, actions):
        return self.client.call("step", actions)

    def close(self):
        if self.client is not None:
            self.client.close()
            self.client = None


def build_webshop_envs(seed, env_num, group_n, profile, is_train, manifest=None, first_iteration=1):
    return WebshopEnvs(seed, env_num, group_n, profile, is_train, manifest, first_iteration)
