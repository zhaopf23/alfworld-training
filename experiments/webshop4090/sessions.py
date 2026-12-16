"""Drop-in WebShop vector environment for the pinned 2025-06-01 release."""
import copy
import json
import os
import random
import sys
from pathlib import Path


class Sessions:
    def __init__(self, seed, env_num, group_n, is_train, env_kwargs):
        import gym
        import numpy as np
        sys.path.insert(0, str(Path(__file__).resolve().parent / 'webshop'))
        from web_agent_site.envs import WebAgentTextEnv

        self.is_train = is_train
        self.env_num, self.group_n = env_num, group_n
        self.num_processes = env_num * group_n
        self.rng = np.random.RandomState(seed)
        self.name = 'train' if is_train else 'val'
        self.root = Path(os.environ['WS_RUN'])
        self.round = 0
        self.envs = []
        state = random.getstate()
        try:
            random.seed(0)
            first = gym.make('WebAgentTextEnv-v0', **env_kwargs)
            self.envs.append(first)
            template = first.unwrapped.server
            for _ in range(1, self.num_processes):
                server = copy.copy(template)
                server.user_sessions = {}
                self.envs.append(gym.make('WebAgentTextEnv-v0', server=server, **env_kwargs))
        finally:
            random.setstate(state)
        self.goal_idxs = range(500, len(template.goals)) if is_train else range(500)
        if len(template.goals) < 516 or len(template.all_products) > 1000:
            raise ValueError('Unexpected WebShop catalog')
        if len({id(e.unwrapped.server.user_sessions) for e in self.envs}) != self.num_processes:
            raise RuntimeError('Shopper state is shared')

    def reset(self):
        import numpy as np
        goals = self.rng.choice(self.goal_idxs, size=self.env_num, replace=False)
        ids = np.repeat(goals, self.group_n).tolist()
        self.round += 1
        self.path = self.root / f'{self.name}-{self.round}.jsonl'
        self.rows = []
        observations, infos = [], []
        for env, idx in zip(self.envs, ids):
            env.unwrapped.server.user_sessions.clear()
            obs, _ = env.reset(session=idx)
            observations.append(obs)
            infos.append(dict(available_actions=env.get_available_actions(), won=False))
            self.rows.append(dict(goal=idx, actions=[], score=0., done=False))
        for i in range(0, len(ids), self.group_n):
            if len(set(observations[i:i+self.group_n])) != 1:
                raise RuntimeError('Different initial pages within a group')
        self.flush()
        return observations, infos

    def flush(self):
        tmp = self.path.with_suffix('.tmp')
        with tmp.open('w') as f:
            for row in self.rows:
                print(json.dumps(row, allow_nan=False), file=f)
        tmp.replace(self.path)

    def step(self, actions):
        if len(actions) != self.num_processes:
            raise ValueError('Wrong action count')
        out = []
        for env, action, row in zip(self.envs, actions, self.rows):
            obs, score, done, info = env.step(action)
            won = bool(done and score == 1.)
            info = dict(info or {})
            info.update(available_actions=env.get_available_actions(), task_score=score, won=won)
            if not row['done']:
                row['actions'].append(str(action))
                row.update(done=bool(done), score=float(score) if done else 0.)
            out.append((obs, 10. if won else 0., done, info))
        self.flush()
        return tuple(list(column) for column in zip(*out))

    def close(self):
        for env in self.envs:
            env.close()


def build_webshop_envs(seed=0, env_num=1, group_n=1, is_train=True, env_kwargs=None):
    return Sessions(seed, env_num, group_n, is_train, env_kwargs)
