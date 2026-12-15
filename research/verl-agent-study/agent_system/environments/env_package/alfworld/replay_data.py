"""Record the commands and environment states needed to replay ALFWorld episodes."""

import hashlib
import json
import os
import tempfile
from pathlib import Path


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def facts_sha256(facts):
    if facts is None:
        raise ValueError("TextWorld did not return logical facts")
    serialized = json.dumps(sorted(str(fact) for fact in facts), ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def snapshot(info, done=False):
    if not info.get("facts_sha256"):
        raise ValueError("A replay snapshot requires a TextWorld facts digest")
    return {
        "observation": info["observation_text"],
        "admissible_commands": list(info["admissible_commands"]),
        "facts_sha256": info["facts_sha256"],
        "won": bool(info["won"]),
        "done": bool(done),
    }


def game_identity(path, data_root):
    game_file = Path(path).resolve(strict=True)
    return {
        "game_id": game_file.relative_to(Path(data_root).resolve()).as_posix(),
        "game_sha256": file_sha256(game_file),
    }


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as stream:
        temporary_path = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)


class AlfWorldTraceRecorder:
    """Write one atomic JSON file per collection, including unsuccessful episodes."""

    def __init__(self, directory, data_root, phase, seed, group_size, max_steps):
        self.directory = Path(directory)
        self.data_root = Path(data_root)
        self.phase = phase
        self.seed = seed
        self.group_size = group_size
        self.max_steps = max_steps
        self.batch_number = 0
        self.episodes = []

    def begin(self, infos):
        if self.episodes:
            self._save()
        self.batch_number += 1
        self.episodes = []
        for index, info in enumerate(infos):
            group = index // self.group_size
            self.episodes.append({
                **game_identity(info["extra.gamefile"], self.data_root),
                "trajectory_id": f"{self.phase}-{self.batch_number:04d}-{index:03d}",
                "group": group,
                "replicate": index % self.group_size,
                "env_seed": self.seed + group,
                "initial": snapshot(info),
                "steps": [],
                "end": None,
            })

    def record(self, responses, actions, infos, dones):
        for episode, response, action, info, done in zip(
            self.episodes, responses, actions, infos, dones, strict=True
        ):
            if episode["end"] is not None:
                continue
            after = snapshot(info, done)
            steps = episode["steps"]
            steps.append({"step": len(steps) + 1, "response": response, "action": action, "after": after})
            if "pickup_bonus" in info:
                steps[-1].update(first_target_pickup=bool(info["first_target_pickup"]),
                                 pickup_bonus=float(info["pickup_bonus"]))
            if after["done"] or len(steps) == self.max_steps:
                episode["end"] = "won" if after["won"] else "terminated" if after["done"] else "step_limit"
        if all(episode["end"] is not None for episode in self.episodes):
            self._save()

    def _save(self):
        path = self.directory / f"{self.phase}-{self.batch_number:04d}.json"
        if path.exists():
            raise FileExistsError(f"Trace destination already exists: {path}")
        write_json(path, {
            "version": 1,
            "phase": self.phase,
            "batch": self.batch_number,
            "max_steps": self.max_steps,
            "episodes": self.episodes,
        })
        self.episodes = []
