import numba
import numpy as np

from PAC_diffusion_policy.common.replay_buffer import ReplayBuffer


@numba.njit
def create_indices(episode_ends, sequence_length, episode_mask, pad_before, pad_after):
    """Map each window to its slice in the buffer and its unpadded slice in the sample."""
    pad_before = min(max(pad_before, 0), sequence_length - 1)
    pad_after = min(max(pad_after, 0), sequence_length - 1)
    indices = []
    for i, end in enumerate(episode_ends):
        if not episode_mask[i]:
            continue
        start = episode_ends[i - 1] if i else 0
        for left in range(start - pad_before, end - sequence_length + pad_after + 1):
            right = left + sequence_length
            first = max(left, start)
            last = min(right, end)
            indices.append((first, last, first - left, last - left))
    if not indices:
        return np.empty((0, 4), dtype=np.int64)
    return np.array(indices, dtype=np.int64)


def get_val_mask(n_episodes, val_ratio, seed=0):
    val_mask = np.zeros(n_episodes, dtype=bool)
    if val_ratio > 0:
        n_val = min(max(1, round(n_episodes * val_ratio)), n_episodes - 1)
        rng = np.random.default_rng(seed)
        val_mask[rng.choice(n_episodes, size=n_val, replace=False)] = True
    return val_mask


def downsample_mask(mask, max_n, seed=0):
    if max_n is None or mask.sum() <= max_n:
        return mask
    rng = np.random.default_rng(seed)
    selected = rng.choice(np.flatnonzero(mask), size=int(max_n), replace=False)
    train_mask = np.zeros_like(mask)
    train_mask[selected] = True
    return train_mask


class SequenceSampler:
    def __init__(self, replay_buffer: ReplayBuffer, sequence_length, pad_before, pad_after, episode_mask):
        if sequence_length < 1:
            raise ValueError("Sequence length must be positive")
        if episode_mask.shape != replay_buffer.episode_ends.shape:
            raise ValueError("Expected one mask entry per episode")
        self.indices = create_indices(
            replay_buffer.episode_ends, sequence_length, episode_mask, pad_before, pad_after)
        self.sequence_length = sequence_length
        self.replay_buffer = replay_buffer

    def __len__(self):
        return len(self.indices)

    def sample_sequence(self, idx):
        """Pad across episode boundaries by repeating the first or last observation and action."""
        first, last, start, end = self.indices[idx]
        result = {}
        for key in self.replay_buffer.keys():
            sample = self.replay_buffer[key][first:last]
            if start > 0 or end < self.sequence_length:
                padded = np.empty((self.sequence_length, *sample.shape[1:]), dtype=sample.dtype)
                padded[:start] = sample[0]
                padded[start:end] = sample
                padded[end:] = sample[-1]
                sample = padded
            result[key] = sample
        return result
