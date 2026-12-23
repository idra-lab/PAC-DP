import os

import h5py
import numpy as np
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.obs_utils as ObsUtils
from tqdm import tqdm

from PAC_diffusion_policy.env.robomimic.robomimic_lowdim_wrapper import RobomimicLowdimWrapper
from PAC_diffusion_policy.env_runner.base_lowdim_runner import BaseLowdimRunner
from PAC_diffusion_policy.model.common.rotation_transformer import RotationTransformer
from PAC_diffusion_policy.policy.base_pac_policy import score_suffix


def create_env(env_meta, obs_keys):
    ObsUtils.initialize_obs_modality_mapping_from_dict({'low_dim': obs_keys})
    return EnvUtils.create_env_from_metadata(
        env_meta=env_meta, render=False, render_offscreen=False, use_image_obs=False,
    )


class RobomimicLowdimRunner(BaseLowdimRunner):
    def __init__(
        self, output_dir, dataset_path, obs_keys, n_train=10, n_train_vis=3, train_start_idx=0,
        n_test=22, n_test_vis=6, test_start_seed=10000, max_steps=400, n_obs_steps=2, n_action_steps=8,
        n_latency_steps=0, render_hw=(256, 256), render_camera_name='agentview', fps=10, crf=22,
        past_action=False, abs_action=False, tqdm_interval_sec=5.0, n_envs=None,
    ):
        dataset_path = os.path.expanduser(dataset_path)
        env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path)
        self.rotation_transformer = None
        if abs_action:
            env_meta['env_kwargs']['controller_configs']['control_delta'] = False
            self.rotation_transformer = RotationTransformer('axis_angle', 'rotation_6d')

        def make_env():
            return RobomimicLowdimWrapper(
                env=create_env(env_meta, obs_keys),
                obs_keys=obs_keys,
                render_hw=render_hw,
                render_camera_name=render_camera_name,
            )

        train_starts = []
        if n_train:
            with h5py.File(dataset_path, 'r') as file:
                for i in range(train_start_idx, train_start_idx + n_train):
                    train_starts.append((i, file[f'data/demo_{i}/states'][0]))

        # Robosuite runs at 20 Hz.
        super().__init__(
            output_dir, make_env, train_starts, n_train_vis=n_train_vis, n_test=n_test,
            n_test_vis=n_test_vis, test_start_seed=test_start_seed, max_steps=max_steps,
            n_obs_steps=n_obs_steps, n_action_steps=n_action_steps, n_latency_steps=n_latency_steps,
            fps=fps, crf=crf, past_action=past_action, tqdm_interval_sec=tqdm_interval_sec, n_envs=n_envs,
            steps_per_render=max(20 // fps, 1),
        )

    def _env_action(self, action):
        if self.rotation_transformer is None:
            return action
        # Each arm has XYZ, a 6D rotation and one gripper command.
        arms = action.reshape(-1, 10)
        rotation = self.rotation_transformer.inverse(arms[:, 3:9])
        converted = np.concatenate([arms[:, :3], rotation, arms[:, 9:]], axis=-1)
        return converted.reshape(*action.shape[:-1], -1)

    def run(self, policy, stochastic=False):
        """Refill finished workers in order. Stateful policies reset the whole batch together."""
        if getattr(policy, 'is_stateful', False):
            return super().run(policy, stochastic)
        suffix = score_suffix(policy, stochastic)
        count = len(self.episodes)
        scores = np.empty(count)
        slots = [i if i < count else None for i in range(self.env.num_envs)]
        next_index = min(count, len(slots))
        obs = self._start_batch(policy, slots, suffix)

        with tqdm(total=count, desc=type(self).__name__, leave=False, mininterval=self.tqdm_interval_sec) as bar:
            while any(index is not None for index in slots):
                obs, rewards, done = self._step(policy, obs, stochastic)
                restart = []
                for slot in np.flatnonzero(done):
                    index = slots[slot]
                    if index is None:
                        continue
                    scores[index] = rewards[slot]
                    if self.episodes[index].record:
                        self.env.call_at([slot], 'render')
                    bar.update(1)
                    if next_index < count:
                        slots[slot] = next_index
                        init = self._initializer(next_index, suffix)
                        self.env.call_at([slot], 'run_dill_function', init)
                        restart.append(slot)
                        next_index += 1
                    else:
                        slots[slot] = None
                if restart:
                    obs[restart] = self.env.reset_at(restart)

        return self._mean_scores(scores, suffix)
