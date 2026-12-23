from typing import Dict

import torch

from PAC_diffusion_policy.policy.base_lowdim_policy import BaseLowdimPolicy
from PAC_diffusion_policy.policy.diffusion_unet_lowdim_mixin import DiffusionUnetLowdimMixin


class DiffusionUnetLowdimPolicy(DiffusionUnetLowdimMixin, BaseLowdimPolicy):
    """Diffusion Policy baseline with a deterministic U-Net."""

    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return self._predict_action(obs_dict, model_kwargs={})

    def compute_loss(self, batch):
        return self._compute_loss(batch, model_kwargs={})

    def nll_bound(self, batches):
        return self._nll_bound(batches, model_kwargs={})
