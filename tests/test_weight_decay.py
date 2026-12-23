"""Weight-decay parameter groups (training.weight_decay_on) and their use in the optimizer built for training.

    python tests/test_weight_decay.py
"""
import os
import sys
from types import SimpleNamespace

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import hydra
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from PAC_diffusion_policy.common.pytorch_util import weight_decay_param_groups
from PAC_diffusion_policy.model.diffusion.bayes_unet1d import BayesianConditionalUnet1D
from PAC_diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from PAC_diffusion_policy.workspace.train_workspace import TrainWorkspace

OmegaConf.register_new_resolver("eval", eval, replace=True)
NET = dict(input_dim=2, global_cond_dim=6, diffusion_step_embed_dim=8, down_dims=(8, 16), kernel_size=3, n_groups=4,
           cond_predict_scale=True)
CONFIGS = ['train_diffusion_unet_ddim_lowdim_workspace', 'pac/train_pac_diffusion_unet_ddim_lowdim_workspace']


def ids(params):
    return {id(p) for p in params}


def test_groups():
    for net in (ConditionalUnet1D(**NET), BayesianConditionalUnet1D(**NET)):
        trainable = [p for p in net.parameters() if p.requires_grad]
        (only,) = weight_decay_param_groups(net, 'all')
        assert ids(only['params']) == ids(trainable) and 'weight_decay' not in only
        decay, no_decay = weight_decay_param_groups(net, 'weights')
        assert no_decay['weight_decay'] == 0.0 and 'weight_decay' not in decay
        assert ids(decay['params']) | ids(no_decay['params']) == ids(trainable)
        assert not ids(decay['params']) & ids(no_decay['params'])
        assert all(p.ndim >= 2 for p in decay['params']) and all(p.ndim == 1 for p in no_decay['params'])
        norms = [p for m in net.modules() if isinstance(m, nn.GroupNorm) for p in m.parameters()]
        assert norms and ids(norms) <= ids(no_decay['params'])
    # the fixed prior is not optimized
    net = BayesianConditionalUnet1D(**NET)
    prior = [p for n, p in net.named_parameters() if '_prior.' in n]
    assert prior and not any(p.requires_grad for p in prior)
    for on in ('all', 'weights'):
        assert not ids(prior) & set().union(*(ids(g['params']) for g in weight_decay_param_groups(net, on)))
    try:
        weight_decay_param_groups(net, 'biases')
    except ValueError:
        pass
    else:
        raise AssertionError('an unknown weight_decay_on must raise')


def build_optimizer(config, weight_decay, weight_decay_on):
    """Build the training optimizer with a small U-Net."""
    with hydra.initialize_config_dir(config_dir=os.path.join(ROOT_DIR, 'PAC_diffusion_policy/config'), version_base=None):
        cfg = hydra.compose(config, overrides=[
            'task=lift_lowdim_abs', 'policy.model.down_dims=[8,16]', 'policy.model.diffusion_step_embed_dim=8',
            f'optimizer.weight_decay={weight_decay}', f'training.weight_decay_on={weight_decay_on}'])
    policy = hydra.utils.instantiate(cfg.policy)
    optimizer = TrainWorkspace.build_optimizer(SimpleNamespace(cfg=cfg, model=policy))
    return optimizer, policy, cfg


def test_one_step_decays_exactly_the_selected_parameters():
    # with zero gradients an AdamW step multiplies decayed parameters by 1 - lr * weight_decay
    for config in CONFIGS:
        for on in ('all', 'weights'):
            optimizer, policy, cfg = build_optimizer(config, 0.1, on)
            assert isinstance(optimizer, torch.optim.AdamW), config
            assert all(g['lr'] == cfg.optimizer.lr for g in optimizer.param_groups)
            assert optimizer.param_groups[0]['weight_decay'] == 0.1
            before = {n: p.detach().clone() for n, p in policy.named_parameters()}
            for group in optimizer.param_groups:
                for p in group['params']:
                    p.grad = torch.zeros_like(p)
            optimizer.step()
            factor = 1 - cfg.optimizer.lr * 0.1
            for n, p in policy.named_parameters():
                decayed = p.requires_grad and (on == 'all' or p.ndim >= 2)
                expected = before[n] * factor if decayed else before[n]
                assert torch.allclose(p.detach(), expected, rtol=0, atol=1e-12), (config, on, n)


def test_default_is_the_original_optimizer():
    # default: weight decay 1e-6 on all parameters
    for config in CONFIGS:
        with hydra.initialize_config_dir(config_dir=os.path.join(ROOT_DIR, 'PAC_diffusion_policy/config'),
                                         version_base=None):
            cfg = hydra.compose(config, overrides=['task=lift_lowdim_abs'])
        assert cfg.training.weight_decay_on == 'all' and cfg.optimizer.weight_decay == 1e-6, config


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print(f'{name}: ok')
