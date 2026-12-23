import h5py
import numpy as np
import torch
from tqdm import tqdm

from PAC_diffusion_policy.common.normalize_util import (
    array_to_stats,
    get_identity_normalizer_from_stat,
    robomimic_abs_action_only_normalizer_from_stat,
)
from PAC_diffusion_policy.common.pytorch_util import dict_apply
from PAC_diffusion_policy.common.replay_buffer import ReplayBuffer
from PAC_diffusion_policy.dataset.base_dataset import BaseLowdimDataset
from PAC_diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from PAC_diffusion_policy.model.common.rotation_transformer import RotationTransformer


class RobomimicReplayLowdimDataset(BaseLowdimDataset):
    def __init__(
        self,
        dataset_path,
        horizon=1,
        pad_before=0,
        pad_after=0,
        obs_keys=('object', 'robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos'),
        abs_action=False,
        rotation_rep='rotation_6d',
        use_legacy_normalizer=False,
        seed=42,
        val_ratio=0.0,
        max_train_episodes=None,
    ):
        self.abs_action = abs_action
        self.use_legacy_normalizer = use_legacy_normalizer
        if abs_action:
            rotation = RotationTransformer(from_rep='axis_angle', to_rep=rotation_rep)

        buffer = ReplayBuffer.create_empty_numpy()
        with h5py.File(dataset_path, 'r') as file:
            demos = file['data']
            for i in tqdm(range(len(demos)), desc="Loading Robomimic demonstrations"):
                demo = demos[f'demo_{i}']
                raw_obs = demo['obs']
                obs = np.concatenate([raw_obs[key] for key in obs_keys], axis=-1).astype(np.float32)
                action = demo['actions'][:].astype(np.float32)
                if abs_action:
                    action = _convert_absolute_actions(action, rotation)
                buffer.add_episode({'obs': obs, 'action': action})

        super().__init__(buffer, horizon, pad_before, pad_after, seed, val_ratio, max_train_episodes)

    def get_normalizer(self) -> LinearNormalizer:
        normalizer = LinearNormalizer()
        stat = array_to_stats(self.replay_buffer['action'])
        if not self.abs_action:
            normalizer['action'] = get_identity_normalizer_from_stat(stat)
        elif self.use_legacy_normalizer:
            normalizer['action'] = _max_abs_normalizer(stat)
        else:
            normalizer['action'] = robomimic_abs_action_only_normalizer_from_stat(stat)
        normalizer['obs'] = _max_abs_normalizer(array_to_stats(self.replay_buffer['obs']))
        return normalizer

    def __getitem__(self, idx):
        return dict_apply(self.sampler.sample_sequence(idx), torch.from_numpy)


def _convert_absolute_actions(action, rotation):
    """Each arm contributes XYZ, an axis-angle rotation and one gripper command."""
    arms = action.reshape(len(action), -1, 7)
    rot = rotation.forward(arms[..., 3:6])
    converted = np.concatenate([arms[..., :3], rot, arms[..., 6:]], axis=-1)
    return converted.reshape(len(action), -1)


def _max_abs_normalizer(stat):
    max_abs = max(stat['max'].max(), -stat['min'].min())
    return SingleFieldLinearNormalizer.create_manual(
        scale=np.full_like(stat['max'], 1 / max_abs if max_abs else 1),
        offset=np.zeros_like(stat['min']),
        input_stats_dict=stat,
    )
