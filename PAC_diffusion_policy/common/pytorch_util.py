import ctypes
import torch


def import_cv2_without_dynamic_openmp():
    """Disable dynamic OpenMP threading before OpenCV is loaded."""
    try:
        ctypes.CDLL('libgomp.so.1').omp_set_dynamic(0)
    except OSError:
        pass


def dict_apply(x, func):
    """Apply a function to the leaves of a nested dictionary."""
    return {key: dict_apply(value, func) if isinstance(value, dict) else func(value)
            for key, value in x.items()}


WEIGHT_DECAY_ON = ('all', 'weights')


def weight_decay_param_groups(module, weight_decay_on):
    """Optimizer parameter groups of the trainable parameters. 'all': every parameter decayed. 'weights': only
    parameters with ndim >= 2 decayed (not biases or norm scales/shifts)."""
    if weight_decay_on not in WEIGHT_DECAY_ON:
        raise ValueError(f"weight_decay_on must be one of {WEIGHT_DECAY_ON}, not {weight_decay_on!r}")
    params = [p for p in module.parameters() if p.requires_grad]
    if weight_decay_on == 'all':
        return [{'params': params}]
    return [{'params': [p for p in params if p.ndim >= 2]},
            {'params': [p for p in params if p.ndim < 2], 'weight_decay': 0.0}]


def optimizer_to(optimizer, device):
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device=device)
    return optimizer
