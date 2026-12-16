"""CPU contract checks. Run against the exact source used for the GPU job."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from hydra import compose, initialize_config_dir
import pyarrow.parquet as pq
from pilot import command, stage, verify_source, write_text_data
from report import report
from sessions import Sessions


class FakeShop:
    def __init__(self, server=None, **options):
        self.unwrapped = self
        self.server = server or SimpleNamespace(user_sessions={}, goals=list(range(800)), all_products=[])

    def reset(self, session):
        self.server.user_sessions[session] = True
        return str(session), None

    def step(self, action):
        return 'done', float(action), True, None

    def get_available_actions(self):
        return {}


def test(src, root):
    verify_source(src)
    dst = stage(src, root)
    flags = command(src, Path('/model'), root)
    with initialize_config_dir(config_dir=str(dst/'verl/trainer/config'), version_base=None):
        cfg = compose(config_name='ppo_trainer', overrides=[k+'='+v for k,v in flags.items()])
    assert cfg.trainer.total_training_steps == cfg.trainer.total_epochs == 5
    assert cfg.trainer.val_before_train and cfg.trainer.test_freq == cfg.trainer.save_freq == 5
    assert cfg.data.train_batch_size == 16 and cfg.env.rollout.n == 8
    assert cfg.algorithm.adv_estimator == 'grpo' and not cfg.algorithm.filter_groups.enable
    assert cfg.actor_rollout_ref.actor.ppo_mini_batch_size == 64
    assert cfg.actor_rollout_ref.actor.optim.lr == 1e-6
    assert cfg.actor_rollout_ref.rollout.max_num_seqs == 16
    assert cfg.actor_rollout_ref.rollout.n == 1 and cfg.env.max_steps == 15
    assert cfg.env.webshop.use_small and not cfg.env.webshop.human_goals
    write_text_data(root)
    for name, n in [('train', 16), ('test', 128)]:
        assert pq.read_table(root/'text'/f'{name}.parquet').num_rows == n

    modules = {'gym': SimpleNamespace(make=lambda name, **kw: FakeShop(**kw)),
               'web_agent_site.envs': SimpleNamespace(WebAgentTextEnv=FakeShop)}
    with patch.dict(sys.modules, modules), patch.dict(os.environ, WS_RUN=str(root)):
        for train, n, k, rounds in [(True, 16, 8, 5), (False, 128, 1, 2)]:
            env = Sessions(0 if train else 1000, n, k, train, {})
            for _ in range(rounds):
                env.reset()
                _, rewards, _, infos = env.step(['0.8', '1']*64)
                assert rewards == [0., 10.]*64 and infos[0]['task_score'] == .8

    with (root/'metrics.jsonl').open('w') as stream:
        for step in range(1, 6):
            record = {'step': step, 'actor/lr': 1e-6, 'actor/grad_norm': .3,
                      'timing_s/gen': 40, 'timing_s/update_actor': 10, 'timing_s/step': 60}
            if step == 5:
                record.update({'timing_s/testing': 30, 'timing_s/save_checkpoint': 10, 'timing_s/step': 100})
            print(json.dumps(record), file=stream)
    (root/'gpu.csv').write_text('header\nt,0,gpu0,121,500,99\nt,1,gpu1,150,500,90\n')
    (root/'train.log').write_text('FULL_ACTOR 1540000000 1540000000')
    base = root/'checkpoints/global_step_5'
    (base/'actor').mkdir(parents=True)
    (base/'data.pt').write_bytes(b'test')
    (base.parent/'latest_checkpointed_iteration.txt').write_text('5')
    for kind in ['model', 'optim', 'extra_state']:
        for rank in range(2):
            (base/'actor'/f'{kind}_world_size_2_rank_{rank}.pt').write_bytes(b'test')
    result = report(root)
    assert result['train_seconds'] == [60]*5 and result['train'][0]['wins'] == 64
    (root/'train-1.jsonl').write_text('')
    try:
        report(root)
    except ValueError:
        return
    raise AssertionError('accepted incomplete rollout')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        test(Path(sys.argv[1]).resolve(), Path(tmp))
    print('PASS: pinned sources, Hydra, parquet, simulated sessions and report (CPU only)')
