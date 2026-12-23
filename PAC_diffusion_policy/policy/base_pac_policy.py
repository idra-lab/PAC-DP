"""PAC-DP objective and rollout helpers for Bayesian and baseline policies."""
from typing import Dict

import numpy as np
import torch

from PAC_diffusion_policy.policy.base_lowdim_policy import BaseLowdimPolicy


class BasePacPolicy(BaseLowdimPolicy):
    """Bayesian policy shared by PAC-DP and BDP."""

    def predict_action(self, obs_dict: Dict[str, torch.Tensor], stochastic=False) -> Dict[str, torch.Tensor]:
        """Use posterior means by default or sample weights when stochastic is True."""
        raise NotImplementedError()

    def pac_bound(self, loss_emp, n_bound, delta=0.025, kl_penalty=1e-5):
        """PAC-Bayes objective, Eq. (9), for the empirical risk R = loss_emp and training-set size n = n_bound:

            R + sqrt(2 R K / n) + 2 K / n,   K = kl_penalty * KL(Q||P) + ln(2 sqrt(n) / delta)

        With kl_penalty = 0, BDP uses only the empirical risk and logs the KL. Returns (objective, KL).
        """
        if kl_penalty < 0:
            raise ValueError(f"kl_penalty must be >= 0 (0: BDP), got {kl_penalty}")
        if kl_penalty == 0:
            with torch.no_grad():
                kl = self.model.compute_kl()
            return loss_emp, kl
        kl = self.model.compute_kl()
        log_term = np.log((2 * np.sqrt(n_bound)) / delta)
        kl_ratio = torch.div(kl * kl_penalty + log_term, n_bound)
        loss = loss_emp + torch.sqrt(2 * loss_emp * kl_ratio) + 2 * kl_ratio
        return loss, kl


def predict_action(policy, obs_dict, stochastic):
    """Predict one action chunk during an environment rollout."""
    if not isinstance(policy, BasePacPolicy):
        return policy.predict_action(obs_dict)
    return policy.predict_action(obs_dict, stochastic=stochastic)


def score_suffix(policy, stochastic):
    """Log-key suffix: '_stochastic'/'_deterministic' for a PAC policy, '' otherwise."""
    if not isinstance(policy, BasePacPolicy):
        return ''
    return '_stochastic' if stochastic else '_deterministic'
