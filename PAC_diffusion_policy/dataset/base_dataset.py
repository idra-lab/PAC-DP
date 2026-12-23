from copy import copy

from torch.utils.data import Dataset

from PAC_diffusion_policy.common.sampler import SequenceSampler, downsample_mask, get_val_mask
from PAC_diffusion_policy.model.common.normalizer import LinearNormalizer


class BaseLowdimDataset(Dataset):
    """Sample fixed-length observation and action windows from whole episodes."""

    def __init__(self, replay_buffer, horizon, pad_before, pad_after, seed, val_ratio, max_train_episodes):
        self.replay_buffer = replay_buffer
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after

        # Capping the training set must not move unused demonstrations into validation.
        self.val_mask = get_val_mask(replay_buffer.n_episodes, val_ratio, seed)
        self.train_mask = downsample_mask(~self.val_mask, max_train_episodes, seed)
        self.sampler = self._make_sampler(self.train_mask)

    def _make_sampler(self, mask):
        return SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=self.horizon,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
            episode_mask=mask,
        )

    def get_validation_dataset(self) -> 'BaseLowdimDataset':
        """Share the replay buffer and sample only held-out episodes."""
        validation = copy(self)
        validation.sampler = self._make_sampler(self.val_mask)
        return validation

    def get_normalizer(self) -> LinearNormalizer:
        """Fit on the full replay buffer, as in the original Diffusion Policy experiments."""
        raise NotImplementedError

    def __len__(self) -> int:
        return len(self.sampler)
