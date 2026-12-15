"""CPU/Gloo test for two-rank group partition, gradient averaging and resume."""
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from check_cpu import Shop, tiny
from protocol import manifest, digest
from train import run


def worker(rank, root):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(root / "rendezvous").as_uri(),
                            rank=rank, world_size=2)
    try:
        cat = dict(sha256="x", cases=[dict(goal_id=i, asin=str(i)) for i in range(200)])
        schedule = manifest(cat, "small", 17)
        config = dict(method="grpo", seed=17, base="fixture", profile="small",
                      schedule=digest(schedule))
        for target in (5, 10):
            actor = tiny()
            run(root, actor, Shop(), config, schedule, target, rank, 2)
            flat = torch.cat([p.detach().flatten() for p in actor.params])
            original = flat.clone()
            dist.broadcast(flat, 0)
            torch.testing.assert_close(original, flat, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(worker, args=(Path(tmp).resolve(),), nprocs=2, join=True)
    print("CPU/Gloo checks passed")
