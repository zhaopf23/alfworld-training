"""CPU validation only. No real WebShop scores or GPU memory claims."""
import contextlib
import io
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from policy import Actor, Memory, collect, synchronize
from protocol import advantages, candidates, manifest, paired, prompt


class Tokenizer:
    pad_token_id = 0

    def encode(self, text, **kwargs):
        return [ord(c) % 100 + 1 for c in text]

    def decode(self, ids):
        return "x" * len(ids)

    def apply_chat_template(self, messages, **kwargs):
        return self.encode(messages[0]["content"])


class Shop:
    """Synthetic 2-turn fixture using the same JSON fields as simulator.py."""
    def call(self, op, values):
        if op == "reset":
            self.goals = values
            self.turn = 0
        else:
            self.turn += 1
        infos = []
        for g, action in zip(self.goals, values, strict=True):
            score = float(action == "click[buy now]" and self.turn == 2)
            infos.append(dict(goal_id=g, instruction="green cotton socks size 7",
                              available_actions=dict(has_search_bar=self.turn == 0,
                                  clickables=[] if self.turn == 0 else ["buy now", "red"]),
                              won=score == 1, task_score=score))
        pages = ["shop" if not self.turn else "cotton socks"] * len(values)
        if not self.turn:
            return pages, infos
        return pages, [10. * i["won"] for i in infos], [self.turn == 2] * len(values), infos


def tiny():
    torch.manual_seed(17)
    config = Qwen2Config(vocab_size=128, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
    model = get_peft_model(Qwen2ForCausalLM(config),
        LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=4, target_modules=["q_proj", "v_proj"]))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    device = torch.device("cpu")
    return Actor(model, Tokenizer(), device, Memory(device), 512, 2)


class Tests(unittest.TestCase):
    def test_schedule(self):
        cat = dict(sha256="x", cases=[dict(goal_id=i, asin=str(i//2)) for i in range(2000)])
        for profile in ["small", "full"]:
            a = manifest(cat, profile, 17)
            self.assertEqual(a, manifest(cat, profile, 17))
            self.assertEqual(len(a["train"]), 150)
            self.assertTrue(all(len(set(row)) == 16 for row in a["train"]))
            self.assertTrue(set(a["dev"]).isdisjoint(sum(a["train"], [])))
            if profile == "full":
                self.assertGreaterEqual(min(sum(a["train"], [])), 1500)
                self.assertGreaterEqual(min(a["dev"]), 500)

    def test_adv(self):
        group = [dict(score=s, steps=[dict(anchor="x", action="start"),
                     dict(anchor=str(i), action="end")]) for i, s in enumerate([0., .5])]
        self.assertEqual(advantages(group, "grpo")["mixed"], 1)
        self.assertEqual(group[1]["steps"][0]["adv"], .25)
        self.assertEqual(advantages(group, "gigpo")["anchor_hits"], 2)
        self.assertAlmostEqual(group[1]["steps"][0]["adv"], .25 * 1.95)
        self.assertAlmostEqual(group[1]["steps"][1]["adv"], .25)
        group[1]["score"] = 0.
        self.assertEqual(advantages(group, "gigpo")["mixed"], 0)
        self.assertTrue(all(t["adv"] == 0 for e in group for t in e["steps"]))

    def test_menu(self):
        options, capped = candidates("blue", dict(has_search_bar=False,
            clickables=[str(i) for i in range(33)] + ["blue", "buy now"]))
        self.assertTrue(capped)
        self.assertIn("click[blue]", options)
        self.assertIn("click[buy now]", options)
        ids, trimmed = prompt(Tokenizer(), "blue", "x" * 5000, [], options, 1024)
        self.assertTrue(trimmed)
        self.assertLessEqual(len(ids), 1024)

    def test_paired(self):
        rows = [dict(id=i, score=0., won=False) for i in range(2)]
        self.assertEqual(paired(rows, rows)["high95"], 0.)
        with self.assertRaises(ValueError):
            paired(rows, rows[::-1])

    def test_train(self):
        for method in ("grpo", "gigpo"):
            actor = tiny()
            before = [p.detach().clone() for p in actor.params]
            actor.probe()
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(before, actor.params)))
            episodes, rows, groups = collect(actor, Shop(), [1, 2], method)
            self.assertEqual(len(rows), 16)
            self.assertGreater(sum(g["mixed"] for g in groups), 0)
            opt = torch.optim.AdamW(actor.params, lr=1e-4)
            actor.gradients(episodes)
            self.assertGreater(synchronize(actor.params), 0)
            opt.step()
            self.assertTrue(any(not torch.equal(x, y) for x, y in zip(before, actor.params)))


    def test_oom_fallback(self):
        import launch
        from subprocess import CompletedProcess
        with tempfile.TemporaryDirectory() as tmp, patch.object(launch, "WORK", Path(tmp)), \
                patch("sys.argv", ["launch", "--name", "sample", "--method", "grpo", "--target", "25"]), \
                contextlib.redirect_stdout(io.StringIO()):
            observed = []
            def worker(cmd, env):
                observed.append((int(cmd[cmd.index("--batch")+1]), int(cmd[cmd.index("--limit")+1])))
                if len(observed) < 4:
                    Path(env["SHOP_OOM_MARKER"]).touch()
                    return CompletedProcess(cmd, 1)
                self.assertEqual(cmd[cmd.index("--target")+1], "5")
                return CompletedProcess(cmd, 0)
            with patch.object(launch.subprocess, "run", worker):
                launch.main()
            self.assertEqual(observed, [(2,2048), (1,2048), (1,1024), (1,512)])
            with patch.object(launch.subprocess, "run", return_value=CompletedProcess([], 2)) as fail:
                with self.assertRaises(SystemExit):
                    launch.main()
                self.assertEqual(fail.call_count, 1)

    def test_exclusive(self):
        import fcntl
        import launch
        with tempfile.TemporaryDirectory() as tmp, patch.object(launch, "WORK", Path(tmp)), \
                patch("sys.argv", ["launch", "--name", "b", "--method", "gigpo"]), \
                contextlib.redirect_stderr(io.StringIO()):
            root = Path(tmp) / "webshop-runs"
            root.mkdir()
            with (root / ".one-method.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(SystemExit):
                    launch.main()

    def test_split_gradient(self):
        actor = tiny()
        episodes, _, _ = collect(actor, Shop(), [1, 2, 3, 4], "gigpo")
        def grad(batch):
            actor.model.zero_grad(set_to_none=True)
            actor.gradients(batch)
            return torch.cat([p.grad.flatten() for p in actor.params])
        whole = grad(episodes)
        partial = (grad(episodes[:16]) + grad(episodes[16:])) / 2
        torch.testing.assert_close(whole, partial, atol=1e-7, rtol=1e-5)

    def test_resume_and_eval(self):
        from train import run
        from protocol import digest
        cat = dict(sha256="x", cases=[dict(goal_id=i, asin=str(i)) for i in range(200)])
        schedule = manifest(cat, "small", 17)
        schedule["dev"] = schedule["dev"][:8]
        config = dict(method="gigpo", seed=17, base="cpu-fixture", profile="small",
                      schedule=digest(schedule))
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            actor = tiny()
            run(folder, actor, Shop(), config, schedule, 5, 0, 1)
            restored = tiny()
            run(folder, restored, Shop(), config, schedule, 5, 0, 1)
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(actor.params, restored.params)))
            self.assertEqual(len(list(folder.glob("checkpoints/step-*/resume.pt"))), 2)
            self.assertEqual(len((folder / "learning-curve.csv").read_text().splitlines()), 3)
            records = (folder / "train-metrics.jsonl").read_text().splitlines()
            self.assertEqual(len(records), 5)
            self.assertTrue(all(json.loads(r)["games"] == 128 for r in records))
            with self.assertRaises(ValueError):
                run(folder, restored, Shop(), dict(config, seed=18), schedule, 10, 0, 1)
            run(folder, restored, Shop(), config, schedule, 10, 0, 1)
            self.assertTrue((folder / "dev-010.json").is_file())


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
