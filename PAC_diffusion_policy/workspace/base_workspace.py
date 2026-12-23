import copy
import pathlib
import random
import tempfile
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import dill
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from PAC_diffusion_policy.common.checkpoint_util import load_checkpoint_payload


class BaseWorkspace:
    include_keys = tuple()
    exclude_keys = tuple()

    def __init__(self, cfg: DictConfig, output_dir: Optional[str] = None):
        self.cfg = cfg
        self._output_dir = output_dir
        self._checkpoint_writer = ThreadPoolExecutor(max_workers=1)
        self._pending_save = None

    @property
    def output_dir(self):
        output_dir = self._output_dir
        if output_dir is None:
            output_dir = HydraConfig.get().runtime.output_dir
        return output_dir

    def run(self):
        raise NotImplementedError()

    def _cuda_rng_device(self):
        # The training device may differ from the default CUDA device.
        device = getattr(self, 'device', torch.device('cuda'))
        return device if device.type == 'cuda' and torch.cuda.is_available() else None

    def wait_for_checkpoint(self):
        """Wait for the background write and propagate any save error."""
        if self._pending_save is not None:
            pending, self._pending_save = self._pending_save, None
            pending.result()

    def save_checkpoint(self, path=None, tag='latest',
            exclude_keys=None,
            include_keys=None,
            use_thread=True):
        """Saves the config, state dicts, include_keys attributes and RNG states."""
        self.wait_for_checkpoint()
        path = self.get_checkpoint_path(tag) if path is None else pathlib.Path(path)
        if exclude_keys is None:
            exclude_keys = tuple(self.exclude_keys)
        if include_keys is None:
            include_keys = tuple(self.include_keys) + ('_output_dir',)

        path.parent.mkdir(parents=True, exist_ok=True)
        cuda_device = self._cuda_rng_device()
        payload = {
            'cfg': self.cfg,
            'state_dicts': dict(),
            'pickles': dict(),
            'last_global_step': self.global_step,
            'rng_state': {
                'cpu_rng_state': torch.get_rng_state(),
                'gpu_rng_state': torch.cuda.get_rng_state(cuda_device) if cuda_device is not None else None,
                'numpy_rng_state': np.random.get_state(),
                'py_rng_state': random.getstate()
            }
        }
        for key, value in self.__dict__.items():
            if hasattr(value, 'state_dict') and hasattr(value, 'load_state_dict'):
                # modules, optimizers and samplers etc
                if key not in exclude_keys:
                    state_dict = value.state_dict()
                    payload['state_dicts'][key] = _copy_to_cpu(state_dict) if use_thread else state_dict
            elif key in include_keys:
                payload['pickles'][key] = dill.dumps(value)
        if use_thread:
            self._pending_save = self._checkpoint_writer.submit(_write_checkpoint, payload, path)
        else:
            _write_checkpoint(payload, path)
        return str(path.absolute())

    def get_checkpoint_path(self, tag='latest'):
        return pathlib.Path(self.output_dir).joinpath('checkpoints', f'{tag}.ckpt')

    def load_payload(self, payload, exclude_keys=None, include_keys=None, **kwargs):
        if exclude_keys is None:
            exclude_keys = tuple()
        if include_keys is None:
            include_keys = payload['pickles'].keys()

        for key, value in payload['state_dicts'].items():
            if key not in exclude_keys:
                self.__dict__[key].load_state_dict(value, **kwargs)
        for key in include_keys:
            if key in payload['pickles']:
                self.__dict__[key] = dill.loads(payload['pickles'][key])
        self.global_step = payload['last_global_step']

        torch.set_rng_state(payload['rng_state']['cpu_rng_state'])
        gpu_rng_state = payload['rng_state'].get('gpu_rng_state')
        cuda_device = self._cuda_rng_device()
        if gpu_rng_state is not None and cuda_device is not None:
            torch.cuda.set_rng_state(gpu_rng_state, cuda_device)
        np.random.set_state(payload['rng_state']['numpy_rng_state'])
        random.setstate(payload['rng_state']['py_rng_state'])

    def load_checkpoint(self, path=None, tag='latest',
            exclude_keys=None,
            include_keys=None,
            **kwargs):
        self.wait_for_checkpoint()
        path = self.get_checkpoint_path(tag) if path is None else pathlib.Path(path)
        payload = load_checkpoint_payload(path, **kwargs)
        self.load_payload(payload,
            exclude_keys=exclude_keys,
            include_keys=include_keys)
        return payload

    @classmethod
    def create_from_checkpoint(cls, path,
            exclude_keys=None,
            include_keys=None,
            **kwargs):
        payload = load_checkpoint_payload(path)
        instance = cls(payload['cfg'])
        instance.load_payload(
            payload=payload,
            exclude_keys=exclude_keys,
            include_keys=include_keys,
            **kwargs)
        return instance


def _write_checkpoint(payload, path):
    """Replace the checkpoint only after the new file has been written successfully."""
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temporary = pathlib.Path(directory) / path.name
        with temporary.open('wb') as file:
            torch.save(payload, file, pickle_module=dill)
        temporary.replace(path)


def _copy_to_cpu(x):
    """Copies to the CPU (also CPU tensors, which training may update in place while the thread writes)."""
    if isinstance(x, torch.Tensor):
        return x.detach().to('cpu', copy=True)
    elif isinstance(x, dict):
        return {k: _copy_to_cpu(v) for k, v in x.items()}
    elif isinstance(x, list):
        return [_copy_to_cpu(k) for k in x]
    else:
        return copy.deepcopy(x)
