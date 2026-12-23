import numpy as np
import torch
from torch.utils.data import DataLoader

from PAC_diffusion_policy.workspace.train_workspace import TrainWorkspace


class TrainDiffusionUnetLowdimWorkspace(TrainWorkspace):
    """Training of DP, BDP and PAC-DP. Validation logs denoising loss and the selected NLL metric."""

    def setup_validation(self, dataset):
        self.nll_method = self.run_cfg.training.get('nll_method', 'bound')
        if self.nll_method not in ('bound', 'ode'):
            raise ValueError("training.nll_method must be 'bound' or 'ode'")
        if self.every('nll_every') > 0 and self.nll_method == 'bound':
            # reference Gaussian of the NLL estimate, from the full training set
            loader = DataLoader(dataset, batch_size=len(dataset),
                                num_workers=self.run_cfg.val_dataloader.num_workers,
                                pin_memory=self.run_cfg.val_dataloader.pin_memory)
            for policy in (self.model, self.ema_model):
                if policy is not None:
                    policy.dataset_info(loader)

    @torch.no_grad()
    def validate(self, policy, step, log):
        nll_due = self.due('nll_every', step)
        if nll_due and self.nll_method == 'ode':
            # Use the same weight draws with and without --nll_only. Preserve the NPE draws.
            devices = [self.device] if self.device.type == 'cuda' else []
            with torch.random.fork_rng(devices=devices):
                for kwargs, suffix in self.eval_modes:
                    nll = policy.ode_nll(self.val_batches(f"Probability-flow ODE NLL{suffix}"), **kwargs)
                    log[f'test_ode_nll_bpd{suffix}'] = nll
        if self.due('val_every', step):
            for kwargs, suffix in self.eval_modes:
                # The last batch can contain fewer windows.
                losses, sizes = [], []
                for batch in self.val_batches(f"Validation loss{suffix}"):
                    losses.append(policy.compute_loss(batch, **kwargs).item())
                    sizes.append(len(batch['action']))
                log[f'test_loss{suffix}'] = np.average(losses, weights=sizes)
        if nll_due and self.nll_method == 'bound':
            for kwargs, suffix in self.eval_modes:
                nll = policy.nll_bound(self.val_batches(f"NLL estimate{suffix}"), **kwargs)
                log[f'test_nll_bpd{suffix}'] = nll.item()
