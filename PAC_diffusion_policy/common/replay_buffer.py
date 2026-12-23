"""In-memory demonstration arrays for PushT and Robomimic."""
import os

import numpy as np
import zarr


class ReplayBuffer:
    """Store consecutive episodes with an exclusive end index for each one."""

    def __init__(self, data, episode_ends):
        n_steps = episode_ends[-1] if len(episode_ends) else 0
        if any(len(array) != n_steps for array in data.values()):
            raise ValueError("Replay arrays must end at the last episode boundary")
        self.data = data
        self.episode_ends = episode_ends

    @classmethod
    def create_empty_numpy(cls):
        return cls({}, np.empty(0, dtype=np.int64))

    @classmethod
    def copy_from_path(cls, zarr_path, keys):
        """Load the selected PushT arrays from a read-only Zarr archive."""
        group = zarr.open(os.path.expanduser(zarr_path), mode='r')
        data = {key: group['data'][key][:] for key in keys}
        return cls(data, group['meta']['episode_ends'][:])

    @property
    def n_episodes(self):
        return len(self.episode_ends)

    def keys(self):
        return self.data.keys()

    def __getitem__(self, key):
        return self.data[key]

    def add_episode(self, data):
        """Append one Robomimic demonstration while loading the dataset."""
        lengths = {len(array) for array in data.values()}
        if len(lengths) != 1 or 0 in lengths:
            raise ValueError("Episode arrays must have the same nonzero length")
        if self.data and self.data.keys() != data.keys():
            raise ValueError("Every episode must have the same fields")
        start = int(self.episode_ends[-1]) if self.n_episodes else 0
        end = start + lengths.pop()
        for key, array in data.items():
            if key not in self.data:
                self.data[key] = array.copy()
            else:
                target = self.data[key]
                if array.shape[1:] != target.shape[1:]:
                    raise ValueError(f"Inconsistent episode shape for {key}")
                target.resize((end, *array.shape[1:]), refcheck=False)
                target[start:end] = array
        self.episode_ends = np.append(self.episode_ends, end)
