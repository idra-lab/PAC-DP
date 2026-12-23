from typing import Dict

import torch

from PAC_diffusion_policy.model.common.module_attr_mixin import ModuleAttrMixin
from PAC_diffusion_policy.model.common.normalizer import LinearNormalizer


class BaseLowdimPolicy(ModuleAttrMixin):
    """Policy interface for low-dimensional observations and actions."""

    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Map obs of shape (batch, observation steps, obs dim) to an action chunk."""
        raise NotImplementedError()

    def reset(self):
        """Called before a rollout. The U-Net policies have no state to reset."""

    def set_normalizer(self, normalizer: LinearNormalizer):
        raise NotImplementedError()
