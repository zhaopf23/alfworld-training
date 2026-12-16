"""No GPU required. Exercise staging, restart, all 150 commits and corruption checks."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import hydra
import numpy as np
from continuity import history, publish, restore, shards, summarize
from long import options, prepare, verify_source


def sessions(seed):
    return SimpleNamespace(envs=SimpleNamespace(round=0, rng=np.random.RandomState(seed)))


def sample(directory, name, session):
    train = name == 'train'
    session.round += 1
    ids = session.rng.choice(range(500, 2000) if train else range(500),
                             16 if train else 128, replace=False)
    with (directory/f'{name}-{session.round}.jsonl').open('w') as stream:
        for goal in np.repeat(ids, 8 if train else 1):
            print(json.dumps(dict(goal=int(goal), score=.5, done=True,
                                  actions=['click[buy now]'])), file=stream)
    return ids


def simulate(root, start, end, checkpoint=None):
    run = root/f'attempt-{start}'
    run.mkdir()
    trainer = SimpleNamespace(global_steps=start, envs=sessions(0), val_envs=sessions(1000),
                              config=SimpleNamespace(trainer=SimpleNamespace(resume_from_path=checkpoint)))
    with patch.dict(os.environ, WS_RUN=str(run), WS_START=str(start)):
        restore(trainer)
        if not start:
            sample(run, 'val', trainer.val_envs.envs)
        for i in range(start+1, end+1):
            trainer.global_steps = i
            ids = sample(run, 'train', trainer.envs.envs)
            data = {'timing_s/step': 40, 'timing_s/update_actor': 10,
                    'timing_s/gen': 20, 'actor/lr': 1e-6, 'actor/grad_norm': .01}
            if i % 5 == 0:
                sample(run, 'val', trainer.val_envs.envs)
                data.update({'timing_s/testing': 5, 'timing_s/save_checkpoint': 2})
                base = run/'checkpoints'/f'global_step_{i}'
                (base/'actor').mkdir(parents=True)
                for file in shards(base):
                    if file.name != 'sampler.json':
                        file.write_bytes(b'fake-shard')
                (base.parent/'latest_checkpointed_iteration.txt').write_text(str(i))
            if i == 10:
                (run/'yield').touch()
            assert publish(trainer, data) == (i == 10)
    return ids


def test(src, root):
    verify_source(src)
    dst = prepare(src, root)
    for method in ('grpo', 'gigpo'):
        for resume in (None, root/'global_step_5'):
            flags = options(src, Path('/model'), root, method, resume, bool(resume))
            with hydra.initialize_config_dir(config_dir=str(dst/'verl/trainer/config'), version_base=None):
                cfg = hydra.compose(config_name='ppo_trainer', overrides=[k+'='+v for k,v in flags.items()])
            assert cfg.trainer.total_training_steps == 150 and cfg.trainer.val_before_train == (resume is None)
            assert cfg.algorithm.adv_estimator == method and cfg.env.rollout.n == 8
            assert cfg.data.train_batch_size == 16 and cfg.actor_rollout_ref.actor.ppo_mini_batch_size == 64
            assert cfg.actor_rollout_ref.rollout.max_num_seqs == (8 if resume else 16)
    sample6 = simulate(root, 0, 6)
    records, base = history(root)
    assert len(records) == 5
    simulate(root, 5, 10, base)
    replay = [json.loads(l)['goal'] for l in (root/'attempt-5/train-6.jsonl').read_text().splitlines()]
    assert replay == np.repeat(sample6, 8).tolist()
    records, base = history(root)
    simulate(root, 10, 150, base)
    records, base = history(root)
    summarize(root, records)
    summary = json.loads((root/'summary.json').read_text())
    assert len(records) == 150 and summary['trajectories'] == 19200 and len(summary['validation']) == 30
    (base/'data.pt').write_bytes(b'wrong')
    try:
        history(root)
    except ValueError as exc:
        assert 'digest mismatch' in str(exc)
    else:
        raise AssertionError('bad checkpoint accepted')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        with patch("continuity.shutil.disk_usage", return_value=SimpleNamespace(free=100*1024**3)):
            test(Path(sys.argv[1]).resolve(), Path(tmp))
    print('PASS CPU: two methods, 5 to 6 replay, 150 steps, 30 commits, corruption rejected')
