import numpy as np
import torch

from PAC_diffusion_policy.common.pytorch_util import dict_apply
from PAC_diffusion_policy.common.replay_buffer import ReplayBuffer
from PAC_diffusion_policy.dataset.base_dataset import BaseLowdimDataset
from PAC_diffusion_policy.model.common.normalizer import LinearNormalizer


class PushTLowdimDataset(BaseLowdimDataset):
    def __init__(
        self,
        zarr_path,
        horizon=1,
        pad_before=0,
        pad_after=0,
        *,
        seed=42,
        val_ratio=0.0,
        max_train_episodes=None,
        train_episodes=None,
    ):
        # Older checkpoints include train_episodes=None in the dataset config.
        if train_episodes is not None:
            raise ValueError("Explicit training episode lists are no longer supported")
        buffer = ReplayBuffer.copy_from_path(zarr_path, keys=['keypoint', 'state', 'action'])
        super().__init__(buffer, horizon, pad_before, pad_after, seed, val_ratio, max_train_episodes)

    @staticmethod
    def _sample_to_data(sample):
        """Combine the nine 2D keypoints with the agent's XY position."""
        keypoints = sample['keypoint']
        obs = np.concatenate([keypoints.reshape(len(keypoints), -1), sample['state'][:, :2]], axis=-1)
        return {'obs': obs, 'action': sample['action']}

    def get_normalizer(self) -> LinearNormalizer:
        normalizer = LinearNormalizer()
        normalizer.fit(self._sample_to_data(self.replay_buffer), mode='limits')
        return normalizer

    def __getitem__(self, idx):
        sample = self.sampler.sample_sequence(idx)
        return dict_apply(self._sample_to_data(sample), torch.from_numpy)
