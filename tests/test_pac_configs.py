"""The PAC-DP config shares every other setting with the DP config, has the paper's defaults, and gives the
variants of the README with its overrides.

    python tests/test_pac_configs.py
"""
import os
import sys
from unittest import SkipTest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import hydra
from omegaconf import OmegaConf

from PAC_diffusion_policy.model.diffusion.bayes_unet1d import PAC_DP_LAYOUT

OmegaConf.register_new_resolver("eval", eval, replace=True)
DP = 'train_diffusion_unet_ddim_lowdim_workspace'
PAC = 'pac/train_pac_diffusion_unet_ddim_lowdim_workspace'
# entries of the DP config that the PAC config changes
DEFINING = {'name', 'policy._target_', 'policy.model._target_'}


def compose(config, overrides=()):
    with hydra.initialize_config_dir(config_dir=os.path.join(ROOT_DIR, 'PAC_diffusion_policy/config'), version_base=None):
        return hydra.compose(config, overrides=list(overrides))


def flat(d, prefix=''):
    out = {}
    for k, v in d.items():
        out.update(flat(v, f'{prefix}{k}.') if isinstance(v, dict) else {f'{prefix}{k}': v})
    return out


def test_pac_dp_shares_the_dp_baseline_settings():
    dp, pac = (flat(OmegaConf.to_container(compose(c))) for c in (DP, PAC))
    assert dp.keys() <= pac.keys(), dp.keys() - pac.keys()
    differ = sorted(k for k in dp.keys() - DEFINING if dp[k] != pac[k])
    assert not differ, {k: (dp[k], pac[k]) for k in differ}


def test_the_paper_defaults():
    cfg = compose(PAC)
    assert cfg.name == 'PAC-DP'
    assert compose(DP).name == 'DP'
    assert cfg.policy.model._target_.endswith('bayes_unet1d.BayesianConditionalUnet1D')
    assert OmegaConf.to_container(cfg.policy.model.bayesian) == PAC_DP_LAYOUT
    m, t = cfg.policy.model, cfg.training
    assert (m.rho_post, m.rho_prior, m.init_post, m.init_prior) == (-4.5, -4.5, 'random', 'random')
    assert m.weight_sampling == 'batch' and t.nll_method == 'bound'
    assert (t.stochastic, t.kl_penalty, t.delta) == (True, 1e-5, 0.025)
    assert not {'pac_objective', 'bounded', 'bound_transform', 'loss_scale'} & set(t)
    assert (cfg.policy.num_inference_steps, cfg.policy.eta, m.dropout) == (10, 1.0, 0.0)
    assert (t.checkpoint_every, t.val_every, t.nll_every) == (5e3, 5e3, 5e3)
    assert cfg.checkpoint_last_N.topk.k == 10
    for task in ('pusht_lowdim', 'lift_lowdim_abs', 'can_lowdim_abs', 'square_lowdim_abs', 'transport_lowdim_abs',
                 'tool_hang_lowdim_abs'):
        runner = compose(PAC, [f'task={task}']).task.env_runner
        assert (runner.n_test, runner.test_start_seed) == (1000, 100000), task


def test_pusht_split():
    cfg = compose(PAC, ['task=pusht_lowdim'])
    cfg.task.dataset.zarr_path = os.path.join(ROOT_DIR, cfg.task.dataset.zarr_path)
    if not os.path.exists(cfg.task.dataset.zarr_path):
        raise SkipTest(f'missing {cfg.task.dataset.zarr_path}')
    for seed in (100, 200, 300):
        cfg.training.seed = seed
        dataset = hydra.utils.instantiate(cfg.task.dataset)
        assert dataset.train_mask.sum() == 144
        assert dataset.val_mask.sum() == 62
        assert not (dataset.train_mask & dataset.val_mask).any()

    cfg.task.dataset.max_train_episodes = 20
    limited = hydra.utils.instantiate(cfg.task.dataset)
    assert limited.train_mask.sum() == 20
    assert (limited.val_mask == dataset.val_mask).all()
    assert (limited.get_validation_dataset().sampler.indices ==
            dataset.get_validation_dataset().sampler.indices).all()

    cfg.task.dataset.val_ratio = 0
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    assert dataset.train_mask.sum() == 20
    assert len(dataset.get_validation_dataset()) == 0


FULL_BNN = [f'policy.model.bayesian.{s}.film=True' for s in ('down', 'mid', 'up')]


def test_the_readme_variants():
    for task in ('pusht_lowdim', 'tool_hang_lowdim_abs'):
        d = compose(PAC, [f'task={task}']).task.dataset
        assert (d.val_ratio, d.max_train_episodes) == (0.3, 200), task
    # BDP
    bdp = compose(PAC, ['training.kl_penalty=0'])
    assert bdp.name == 'BDP' and bdp.training.kl_penalty == 0
    # DP-D, DP-WD
    cfg = compose(DP, ['policy.model.dropout=0.6', 'optimizer.weight_decay=1e-1', 'training.weight_decay_on=weights'])
    assert cfg.policy.model.dropout == 0.6
    assert (cfg.optimizer.weight_decay, cfg.training.weight_decay_on) == (0.1, 'weights')
    # Full BNN (Table IV)
    cfg = compose(PAC, FULL_BNN)
    assert all(cfg.policy.model.bayesian[s].film for s in ('down', 'mid', 'up'))
    assert not cfg.policy.model.bayesian.time_encoder
    # The Full BNN must start at its prior, including both downsampling convolutions.
    model = hydra.utils.instantiate(cfg.policy.model, down_dims=[8, 16, 32], diffusion_step_embed_dim=8)
    assert model.compute_kl().item() == 0.0


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            try:
                fn()
            except SkipTest as exc:
                print(f'{name}: skipped ({exc})')
            else:
                print(f'{name}: ok')
