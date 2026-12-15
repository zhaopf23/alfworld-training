"""CPU-only checks for split isolation, checkpoint selection and rollout auditing."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from clean_transfer import (
    CLEAN, PICK_TWO, TOTAL, WIDTH, GROUP, audit, dev_cases, make_schedule, read, select_step,
    train, validate_schedule, write_json,
)


class CleanTransferTest(unittest.TestCase):
    def test_clean_only_and_reproducible(self):
        pool = [f"json_2.1.1/train/{task}-test/trial_{i}/game.tw-pddl"
                for task in (CLEAN, PICK_TWO) for i in range(WIDTH + 3)]

        def inspect(path):
            self.assertIn(f"/{CLEAN}-", path)
            return {"game_id": path}

        schedule = make_schedule(pool, inspect, 17)
        self.assertEqual(schedule, make_schedule(reversed(pool), inspect, 17))
        self.assertEqual(len(schedule["training_schedule"]), TOTAL)
        validate_schedule(schedule, 17)
        rows = schedule["training_schedule"]
        ids = [game["game_id"] for row in rows for game in row["games"]]
        for offset in range(0, len(ids), WIDTH + 3):
            cycle = ids[offset:offset + WIDTH + 3]
            self.assertEqual(len(set(cycle)), len(cycle))
        games = schedule["training_schedule"][0]["games"]
        games[0] = {"game_id": pool[-1]}
        with self.assertRaises(ValueError):
            validate_schedule(schedule, 17)
        games[0] = dev_cases(CLEAN, 27)["games"][0]
        with self.assertRaises(ValueError):
            validate_schedule(schedule, 17)

    def test_sampling_budget_and_minimum_pool(self):
        self.assertEqual((WIDTH, GROUP), (16, 8))
        pool = [f"json_2.1.1/train/{CLEAN}-test/trial_{i}/game.tw-pddl" for i in range(WIDTH)]
        with self.assertRaisesRegex(ValueError, "at least 16"):
            make_schedule(pool[:-1], lambda p: {"game_id": p}, 17)
        validate_schedule(make_schedule(pool, lambda p: {"game_id": p}, 17), 17)

    def test_launch_uses_isolated_batch_for_both_methods(self):
        work = Path("clean-transfer/16x8/seed-17")
        for method, gpus in (("grpo", 1), ("gigpo", 2)):
            with self.subTest(method=method), patch("clean_transfer.subprocess.run") as launch:
                train(work / method, work, method, 17, gpus, "", 0, 1, preview=True)
                env = launch.call_args.kwargs["env"]
                self.assertEqual((env["TRAIN_DATA_SIZE"], env["GROUP_SIZE"]), ("16", "8"))
                self.assertEqual(env["ALF_PREPARE_TEXT_BATCH"], "1")
                self.assertEqual(env["PPO_MINI_BATCH_SIZE"], "64")

    def test_fixed_development_families(self):
        clean = {r["game_id"] for r in dev_cases(CLEAN, 27)["games"]}
        transfer = {r["game_id"] for r in dev_cases(PICK_TWO, 24)["games"]}
        self.assertEqual((len(clean), len(transfer), len(clean & transfer)), (27, 24, 0))

    def test_two_consecutive_checks_above_both_thresholds(self):
        self.assertIsNone(select_step({0: 0, 10: 12, 25: 11, 50: 8, 75: 12}))
        self.assertIsNone(select_step({0: 7, 25: 11, 50: 11}))
        self.assertIsNone(select_step({0: 3, 25: 15, 75: 15}))
        self.assertEqual(select_step({0: 1, 25: 9, 50: 10, 75: 14}), 50)
        self.assertEqual(select_step({0: 7, 25: 10, 50: 12, 75: 12}), 75)

    def test_audit_checks_pre_action_menu(self):
        episodes = []
        for game in range(WIDTH):
            for attempt in range(GROUP):
                episodes.append({
                    "game_id": f"json_2.1.1/train/{CLEAN}-x/trial_{game}/game.tw-pddl",
                    "end": "won" if game == 0 and attempt == 0 else "step_limit",
                    "initial": {"admissible_commands": ["look"]},
                    "steps": [{"action": "look", "after": {"admissible_commands": []}}],
                })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "traces").mkdir()
            write_json(path / "traces/train-0001.json", {"episodes": episodes})
            audit(path, 25, 26)
            report = read(path / "audit.json")
            self.assertEqual((report["distinct_games"], report["groups"], report["episodes"]), (16, 16, 128))
            self.assertEqual((report["wins"], report["groups_with_both_outcomes"], report["outside_menu"]),
                             (1, 1, 0))
            for bad in (episodes[:8], episodes[:-1] + [episodes[0]]):
                write_json(path / "traces/train-0001.json", {"episodes": bad})
                with self.assertRaisesRegex(ValueError, "Unexpected rollout"):
                    audit(path, 25, 26)


if __name__ == "__main__":
    unittest.main()
