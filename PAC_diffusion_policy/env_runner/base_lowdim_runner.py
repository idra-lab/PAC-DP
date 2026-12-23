from functools import partial
from pathlib import Path
from typing import NamedTuple, Optional
from uuid import uuid4

import dill
import numpy as np
import torch
from tqdm import tqdm

from PAC_diffusion_policy.gym_util.async_vector_env import AsyncVectorEnv
from PAC_diffusion_policy.gym_util.multistep_wrapper import MultiStepWrapper
from PAC_diffusion_policy.gym_util.video_recorder import VideoRecorder
from PAC_diffusion_policy.gym_util.video_recording_wrapper import VideoRecordingWrapper
from PAC_diffusion_policy.policy.base_pac_policy import predict_action, score_suffix


class Episode(NamedTuple):
    split: str
    seed: int
    record: bool
    state: Optional[np.ndarray] = None


def _prepare_episode(env, episode, video_path):
    """Run in the worker before reset. Robomimic training episodes start at demonstration states."""
    video = env.env
    video.file_path = video_path
    if hasattr(video.env, 'init_state'):
        video.env.init_state = episode.state
    if episode.state is None:
        env.seed(episode.seed)


class BaseLowdimRunner:
    def __init__(
        self, output_dir, make_env, train_starts, *, n_train_vis, n_test, n_test_vis, test_start_seed,
        max_steps, n_obs_steps, n_action_steps, n_latency_steps, n_envs, fps, crf, tqdm_interval_sec,
        past_action, steps_per_render=1,
    ):
        # Older checkpoints include past_action=False in the runner config.
        if past_action:
            raise ValueError("The low-dimensional diffusion policies do not condition on past actions")
        self.output_dir = Path(output_dir)
        self.n_obs_steps = n_obs_steps
        self.n_latency_steps = n_latency_steps
        self.tqdm_interval_sec = tqdm_interval_sec
        self.episodes = [
            Episode('train', index, i < n_train_vis, state)
            for i, (index, state) in enumerate(train_starts)
        ]
        self.episodes.extend(
            Episode('test', test_start_seed + i, i < n_test_vis) for i in range(n_test)
        )
        if n_envs is None:
            n_envs = len(self.episodes)
        if not self.episodes or n_envs < 1:
            raise ValueError("Rollouts require at least one episode and one environment")

        def env_fn():
            env = VideoRecordingWrapper(
                make_env(),
                video_recorder=VideoRecorder(fps=fps, crf=crf),
                steps_per_render=steps_per_render,
            )
            return MultiStepWrapper(
                env, n_obs_steps=n_obs_steps + n_latency_steps, n_action_steps=n_action_steps,
                max_episode_steps=max_steps,
            )

        self.env = AsyncVectorEnv([env_fn] * n_envs)

    def _initializer(self, index, suffix):
        # Fill an idle slot with the first initial condition, without recording it.
        episode = self.episodes[0 if index is None else index]
        path = None
        if index is not None and episode.record:
            media = self.output_dir / 'media'
            media.mkdir(parents=True, exist_ok=True)
            path = str(media / f'{episode.split}_{episode.seed}{suffix}_{uuid4().hex}.mp4')
        return dill.dumps(partial(_prepare_episode, episode=episode, video_path=path))

    def _start_batch(self, policy, indices, suffix):
        args = [(self._initializer(i, suffix),) for i in indices]
        self.env.call_each('run_dill_function', args_list=args)
        obs = self.env.reset()
        policy.reset()
        return obs

    def _policy_obs(self, obs):
        return obs

    def _env_action(self, action):
        return action

    @torch.no_grad()
    def _step(self, policy, obs, stochastic):
        # Simulate latency by dropping the newest observations and the earliest actions.
        obs = self._policy_obs(obs[:, :self.n_obs_steps])
        inputs = {'obs': torch.from_numpy(obs.astype(np.float32)).to(policy.device)}
        result = predict_action(policy, inputs, stochastic)
        action = result['action'][:, self.n_latency_steps:].detach().cpu().numpy()
        if not np.isfinite(action).all():
            raise RuntimeError("Policy produced a non-finite action")
        # MultiStepWrapper returns the maximum reward since the episode began.
        obs, scores, done, _ = self.env.step(self._env_action(action))
        return obs, scores, done

    def _run_batches(self, policy, stochastic, suffix):
        """Keep the policy batch size fixed, including for the last partial batch."""
        size = self.env.num_envs
        count = len(self.episodes)
        scores = []
        videos = []
        with tqdm(total=count, desc=type(self).__name__, leave=False, mininterval=self.tqdm_interval_sec) as bar:
            for start in range(0, count, size):
                indices = list(range(start, min(start + size, count)))
                active = len(indices)
                indices.extend([None] * (size - active))
                obs = self._start_batch(policy, indices, suffix)
                while True:
                    obs, rewards, done = self._step(policy, obs, stochastic)
                    if done.all():
                        break
                scores.extend(rewards[:active])
                videos.extend(self.env.render()[:active])
                bar.update(active)
        return scores, videos

    def _mean_scores(self, scores, suffix):
        result = {}
        for split in ('train', 'test'):
            values = [score for episode, score in zip(self.episodes, scores) if episode.split == split]
            if values:
                result[f'{split}/mean_score{suffix}'] = np.mean(values)
        return result

    def run(self, policy, stochastic=False):
        suffix = score_suffix(policy, stochastic)
        scores, _ = self._run_batches(policy, stochastic, suffix)
        return self._mean_scores(scores, suffix)
