from typing import Dict

import torch

from PAC_diffusion_policy.policy.base_pac_policy import BasePacPolicy
from PAC_diffusion_policy.policy.diffusion_unet_lowdim_mixin import DiffusionUnetLowdimMixin


class PacDiffusionUnetLowdimPolicy(DiffusionUnetLowdimMixin, BasePacPolicy):
    """PAC-DP policy with a Bayesian U-Net, also used for the BDP baseline."""

    def predict_action(self, obs_dict: Dict[str, torch.Tensor], stochastic=False) -> Dict[str, torch.Tensor]:
        """Use posterior means or draw weights once for the entire denoising chain."""
        if not stochastic:
            return self._predict_action(obs_dict, model_kwargs={'stochastic': False})
        with self.model.one_weight_sample():
            return self._predict_action(obs_dict, model_kwargs={'stochastic': True})

    def compute_loss(self, batch, stochastic=False):
        return self._compute_loss(batch, model_kwargs={'stochastic': stochastic})

    def nll_bound(self, batches, stochastic=False):
        return self._nll_bound(batches, model_kwargs={'stochastic': stochastic})
