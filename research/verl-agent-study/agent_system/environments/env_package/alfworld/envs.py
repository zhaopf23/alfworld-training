# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import json
from pathlib import Path

import yaml
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import ray

from agent_system.environments.env_package.alfworld.alfworld.agents.environment import get_environment
from agent_system.environments.env_package.alfworld.replay_data import facts_sha256
from agent_system.environments.env_package.alfworld.training_tasks import TrainingSchedule, picked_target

ALF_ACTION_LIST=["pass", "goto", "pick", "put", "open", "close", "toggle", "heat", "clean", "cool", "slice", "inventory", "examine", "look"]
ALFWORLD_TW_CONFIG = Path(__file__).with_name("configs") / "config_tw.yaml"
# ALF_ITEM_LIST =

def load_config_file(path):
    assert os.path.exists(path), "Invalid config file"
    with open(path) as reader:
        config = yaml.safe_load(reader)
    return config

def get_obs_image(env):
    import torch
    import torchvision.transforms as T

    transform = T.Compose([T.ToTensor()])
    current_frames = env.get_frames()
    image_tensors = [transform(i).cuda() for i in current_frames]
    for i in range(len(image_tensors)):
        image_tensors[i] = image_tensors[i].permute(1, 2, 0)
        image_tensors[i]*= 255
        image_tensors[i] = image_tensors[i].int()
        image_tensors[i] = image_tensors[i][:,:,[2,1,0]]
    image_tensors = torch.stack(image_tensors, dim=0)
    return image_tensors

def compute_reward(info, multi_modal=False):
    if multi_modal:
        reward = 10.0 * float(info['won']) + float(info['goal_condition_success_rate'])
    else:
        reward = 10.0 * float(info['won'])
    return reward

class AlfworldWorker:
    """
    Ray remote actor that replaces the worker function.
    Each actor holds one environment instance.
    """
    
    def __init__(self, config, seed, base_env, game_file=None, record_facts=False, scheduled=False):
        self.base_env = base_env
        self.seed = seed
        self.record_facts = record_facts
        self.sync_text = scheduled and config['env']['type'] == 'AlfredTWEnv'
        self.env = None
        if not scheduled:
            self._open(game_file)

    def _open(self, game_file):
        if self.env is not None:
            self.env.close()
        base_env = self.base_env
        if game_file is not None:
            base_env.game_files = [game_file]
            base_env.num_games = 1
        init_kwargs = {"include_facts": True} if self.record_facts else {}
        if self.sync_text:
            init_kwargs["asynchronous"] = False
        self.env = base_env.init_env(batch_size=1, **init_kwargs)
        self.env.seed(self.seed)

    def _add_replay_info(self, obs, infos):
        infos["observation_text"] = obs
        if self.record_facts:
            infos["facts_sha256"] = [facts_sha256(infos.pop("facts")[0])]
    
    def step(self, action):
        """Execute a step in the environment"""
        actions = [action] 
        
        obs, scores, dones, infos = self.env.step(actions)
        self._add_replay_info(obs, infos)
        return obs, scores, dones, infos
    
    def reset(self, game_file=None):
        """Reset the environment"""
        if game_file is not None:
            self._open(game_file)
        obs, infos = self.env.reset()
        self._add_replay_info(obs, infos)
        return obs, infos
    
    def getobs(self):
        """Get current observation image"""
        image = get_obs_image(self.env)
        image = image.cpu()  
        return image

class AlfworldWorkerGroup:
    def __init__(self, config, base_env, seeds, record_facts):
        from copy import copy

        self.envs = [
            AlfworldWorker(config, seed, copy(base_env), record_facts=record_facts, scheduled=True)
            for seed in seeds
        ]

    def step(self, actions):
        return [env.step(action) for env, action in zip(self.envs, actions, strict=True)]

    def reset(self, paths):
        return [env.reset(path) for env, path in zip(self.envs, paths, strict=True)]


class AlfworldEnvs(gym.Env):
    def __init__(self, alf_config_path, seed, env_num, group_n, resources_per_worker, is_train=True, env_kwargs={}):
        super().__init__()
        
        # Initialize Ray if not already initialized
        if not ray.is_initialized():
            ray.init()
            
        eval_dataset = env_kwargs.get('eval_dataset', 'eval_in_distribution')
        config = load_config_file(alf_config_path)
        env_type = config['env']['type']
        base_env = get_environment(env_type)(config, train_eval='train' if is_train else eval_dataset)
        self.multi_modal = (env_type == 'AlfredThorEnv')
        manifest = env_kwargs.get("training_manifest") if is_train else None
        self.schedule = None
        if manifest:
            self.schedule = TrainingSchedule(manifest, os.environ["ALFWORLD_DATA"], env_kwargs["first_iteration"], env_num)
        self.pickup_bonus = env_kwargs.get("pickup_bonus", 0) if is_train else 0
        if self.pickup_bonus and not self.schedule:
            raise ValueError("The matched pickup reward requires a training manifest")
        record_facts = env_kwargs.get("record_facts", False) or bool(self.schedule)
        if record_facts and env_type != "AlfredTWEnv":
            raise ValueError("ALFWorld replay recording requires the TextWorld environment")
        if is_train and env_kwargs.get("sort_train_games", False):
            base_env.game_files.sort()
        self.num_processes = env_num * group_n
        self.group_n = group_n

        self.fixed_eval_games = None
        if not is_train and env_kwargs.get('fixed_eval_tasks', False):
            games = sorted(base_env.game_files)
            if env_num > len(games):
                raise ValueError("Fixed evaluation needs one distinct game per environment")
            indices = np.random.RandomState(seed).choice(len(games), size=env_num, replace=False)
            self.fixed_eval_games = [games[index] for index in indices]

        self.worker_group_size = 8 if self.schedule and env_type == 'AlfredTWEnv' else 1
        if self.worker_group_size > 1:
            group_worker = ray.remote(**resources_per_worker)(AlfworldWorkerGroup)
            seeds = [seed + (i // self.group_n) for i in range(self.num_processes)]
            self.workers = [
                group_worker.remote(config, base_env, seeds[i:i + self.worker_group_size], record_facts)
                for i in range(0, self.num_processes, self.worker_group_size)
            ]
        else:
            # One Ray actor per environment for the other execution modes.
            env_worker = ray.remote(**resources_per_worker)(AlfworldWorker)
            self.workers = []
            for i in range(self.num_processes):
                game_file = self.fixed_eval_games[i // self.group_n] if self.fixed_eval_games is not None else None
                worker = env_worker.remote(
                    config, seed + (i // self.group_n), base_env,
                    game_file=game_file, record_facts=record_facts, scheduled=bool(self.schedule),
                )
                self.workers.append(worker)

        self.prev_admissible_commands = [None for _ in range(self.num_processes)]

    def _group_call(self, method, values):
        futures = [
            getattr(worker, method).remote(values[i:i + self.worker_group_size])
            for i, worker in zip(range(0, self.num_processes, self.worker_group_size), self.workers, strict=True)
        ]
        return [result for group in ray.get(futures) for result in group]

    def step(self, actions):
        assert len(actions) == self.num_processes, \
            "The num of actions must be equal to the num of processes"

        if self.worker_group_size > 1:
            results = self._group_call("step", actions)
        else:
            results = ray.get([
                worker.step.remote(action) for worker, action in zip(self.workers, actions, strict=True)
            ])

        # Collect results
        text_obs_list = []
        image_obs_list = []
        rewards_list = []
        dones_list = []
        info_list = []

        for i, (obs, scores, dones, info) in enumerate(results):
            for k in info.keys():
                info[k] = info[k][0]

            text_obs_list.append(obs[0])
            dones_list.append(dones[0])
            info_list.append(info)

            self.prev_admissible_commands[i] = info['admissible_commands']
            reward = compute_reward(info, self.multi_modal)
            if self.schedule:
                before = self.previous_states[i]
                after = {"facts_sha256": info["facts_sha256"], "observation": obs[0],
                         "admissible_commands": info["admissible_commands"]}
                first = not self.has_picked[i] and picked_target(self.targets[i], actions[i], before, after)
                self.has_picked[i] |= first
                self.previous_states[i] = after
                info["first_target_pickup"] = first
                info["pickup_bonus"] = self.pickup_bonus * first
                reward += info["pickup_bonus"]
            rewards_list.append(reward)

        if self.multi_modal:
            image_obs_list = self.getobs()
        else:
            image_obs_list = None

        return text_obs_list, image_obs_list, rewards_list, dones_list, info_list

    def reset(self):
        """
        Send the reset command to all workers at once and collect initial obs/info from each environment.
        """
        text_obs_list = []
        image_obs_list = []
        info_list = []

        if self.schedule:
            entries = [entry for entry in self.schedule.current() for _ in range(self.group_n)]
            if self.worker_group_size > 1:
                results = self._group_call("reset", [path for path, _ in entries])
            else:
                results = ray.get([
                    worker.reset.remote(path) for worker, (path, _) in zip(self.workers, entries, strict=True)
                ])
            self.previous_states = []
            self.has_picked = [False] * self.num_processes
            self.targets = [Path(path).parts[-3].split("-")[1].lower() for path, _ in entries]
        else:
            results = ray.get([worker.reset.remote() for worker in self.workers])

        # Collect results
        for i, (obs, info) in enumerate(results):
            for k in info.keys():
                info[k] = info[k][0] 
            text_obs_list.append(obs[0])
            self.prev_admissible_commands[i] = info['admissible_commands']
            info_list.append(info)

            if self.schedule:
                path, expected = entries[i]
                if info["extra.gamefile"] != path or info["facts_sha256"] != expected:
                    raise ValueError(f"Scheduled start differed for {path}")
                self.previous_states.append(info.copy())
        if self.schedule:
            self.schedule.iteration += 1

        if self.fixed_eval_games is not None:
            actual_games = [info['extra.gamefile'] for info in info_list]
            assert actual_games == self.fixed_eval_games, "Evaluation tasks changed"
            print("ALFWORLD_FIXED_EVAL_GAMES=" + json.dumps(actual_games), flush=True)

        if self.multi_modal:
            image_obs_list = self.getobs()
        else:
            image_obs_list = None

        return text_obs_list, image_obs_list, info_list

    def getobs(self):
        """
        Ask each worker to return its current frame image.
        Usually needed only for multi-modal environments; otherwise can return None.
        """
        futures = []
        for worker in self.workers:
            future = worker.getobs.remote()
            futures.append(future)

        images = ray.get(futures)
        return images

    @property
    def get_admissible_commands(self):
        """
        Simply return the prev_admissible_commands stored by the main process.
        You could also design it to fetch after each step or another method.
        """
        return self.prev_admissible_commands

    def close(self):
        """
        Close all workers
        """
        # Kill all Ray actors
        for worker in self.workers:
            ray.kill(worker)

def build_alfworld_envs(alf_config_path, seed, env_num, group_n, resources_per_worker, is_train=True, env_kwargs={}):
    return AlfworldEnvs(alf_config_path, seed, env_num, group_n, resources_per_worker, is_train, env_kwargs)
