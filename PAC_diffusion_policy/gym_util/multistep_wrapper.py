from collections import defaultdict, deque

import dill
import gym
import numpy as np
from gym.vector.utils import batch_space


class MultiStepWrapper(gym.Wrapper):
    """Execute action chunks and report the maximum reward since reset."""

    def __init__(self, env, n_obs_steps, n_action_steps, max_episode_steps=None):
        super().__init__(env)
        self.action_space = batch_space(env.action_space, n_action_steps)
        self.observation_space = batch_space(env.observation_space, n_obs_steps)
        self.max_episode_steps = max_episode_steps
        self.n_obs_steps = n_obs_steps

    def reset(self):
        obs = self.env.reset()
        # Pad the initial observation history with the first observation.
        self.obs = deque([obs] * self.n_obs_steps, maxlen=self.n_obs_steps)
        self.info = defaultdict(lambda: deque(maxlen=self.n_obs_steps))
        self.steps = 0
        self.max_reward = -np.inf
        self.done = False
        return np.stack(self.obs)

    def step(self, action):
        for act in action:
            # Finished workers wait for the runner to assign the next episode.
            if self.done:
                break
            obs, reward, self.done, info = self.env.step(act)
            self.obs.append(obs)
            self.max_reward = np.maximum(self.max_reward, reward)
            self.steps += 1
            if self.max_episode_steps is not None and self.steps >= self.max_episode_steps:
                self.done = True
            for key, value in info.items():
                self.info[key].append(value)
        infos = {key: np.asarray(values) for key, values in self.info.items()}
        return np.stack(self.obs), self.max_reward, self.done, infos

    def run_dill_function(self, dill_fn):
        return dill.loads(dill_fn)(self)
