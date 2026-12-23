import numpy as np

from PAC_diffusion_policy.model.common.normalizer import SingleFieldLinearNormalizer


def get_identity_normalizer_from_stat(stat):
    return SingleFieldLinearNormalizer.create_manual(
        scale=np.ones_like(stat['min']),
        offset=np.zeros_like(stat['min']),
        input_stats_dict=stat,
    )


def robomimic_abs_action_only_normalizer_from_stat(stat):
    """Scale each arm's XYZ position to [-1, 1] and keep rotation and gripper values unchanged."""
    low, high = stat['min'], stat['max']
    dim = high.shape[-1]
    arm_dim = dim // 2 if dim > 10 else dim
    position = np.arange(dim) % arm_dim < 3

    scale = np.ones_like(high)
    offset = np.zeros_like(high)
    span = high - low
    varying = position & (span >= 1e-7)
    scale[varying] = 2 / span[varying]
    offset[position] = -scale[position] * low[position]
    offset[varying] -= 1

    # Rotation and gripper coordinates already have a nominal range of [-1, 1].
    info = {key: values.copy() for key, values in stat.items()}
    for key, value in (('min', -1), ('max', 1), ('mean', 0), ('std', 1)):
        info[key][~position] = value
    return SingleFieldLinearNormalizer.create_manual(
        scale=scale, offset=offset, input_stats_dict=info,
    )


def array_to_stats(arr: np.ndarray):
    return {
        'min': np.min(arr, axis=0),
        'max': np.max(arr, axis=0),
        'mean': np.mean(arr, axis=0),
        'std': np.std(arr, axis=0),
    }
