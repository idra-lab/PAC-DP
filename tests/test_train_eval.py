"""Small CPU training and evaluation runs on Lift. Requires MuJoCo and the Lift dataset.

    python tests/test_train_eval.py
"""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest import SkipTest

import dill
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
LIFT = ROOT_DIR / 'data/robomimic/datasets/lift/ph/low_dim_abs.hdf5'
# Skip warmup so the first update moves the posterior away from the prior.
SMALL = [
    'task=lift_lowdim_abs', 'task.dataset.val_ratio=0.02', 'task.dataset.max_train_episodes=10',
    'policy.model.down_dims=[16,32]', 'training.device=cpu', 'training.num_updates=2',
    'training.lr_warmup_steps=0', 'training.checkpoint_every=2', 'training.rollout_every=0',
    'training.val_every=2', 'training.max_val_steps=2', 'logging.mode=disabled',
    'dataloader.batch_size=8', 'val_dataloader.batch_size=8',
    'dataloader.num_workers=0', 'val_dataloader.num_workers=0',
    'task.env_runner.n_test=1', 'task.env_runner.n_envs=1', 'task.env_runner.max_steps=10',
]
DP = 'train_diffusion_unet_ddim_lowdim_workspace'
PAC = 'pac/train_pac_diffusion_unet_ddim_lowdim_workspace'
# Each entry gives the config, overrides and metrics expected at step 2.
METHODS = {
    'dp': (DP, ['training.nll_every=2'], ['test_loss', 'test_nll_bpd']),
    'pac_dp': (PAC, ['training.nll_every=2'],
               ['test_loss_deterministic', 'test_loss_stochastic', 'test_nll_bpd_deterministic',
                'test_nll_bpd_stochastic', 'kl_train', 'snr/median']),
    'bdp': (PAC, ['training.kl_penalty=0'], ['kl_train', 'emp_risk_train']),
    'dp_dropout': (DP, ['policy.model.dropout=0.6'], ['test_loss']),
    'dp_wd': (DP, ['optimizer.weight_decay=0.1', 'training.weight_decay_on=weights'], ['test_loss']),
    'pac_dp_dropout': (PAC, ['policy.model.dropout=0.2'], ['test_loss_deterministic']),
    'full_bnn': (PAC, [f'policy.model.bayesian.{part}.film=True' for part in ('down', 'mid', 'up')],
                 ['test_loss_deterministic', 'kl_train']),
}


def run(args, expected_error=None):
    env = {**os.environ, 'HYDRA_FULL_ERROR': '1'}
    env.setdefault('MUJOCO_GL', 'egl')
    result = subprocess.run([sys.executable, *args], cwd=ROOT_DIR, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if expected_error is None:
        assert result.returncode == 0, f"{args[0]} failed\n{result.stdout[-3000:]}"
    else:
        assert result.returncode != 0 and expected_error in result.stdout, (
            f"Expected {expected_error} from {args[0]}\n{result.stdout[-3000:]}")


def train(name, out, more=(), expected_error=None):
    config, extra, _ = METHODS[name]
    run(['train.py', f'--config-name={config}', *SMALL, *extra, *more, f'hydra.run.dir={out}'], expected_error)
    if expected_error is None:
        with (out / 'logs.json.txt').open() as f:
            return [json.loads(line) for line in f]


def evaluate(run_dir, flags):
    out = run_dir / ('eval_' + ('_'.join(f.strip('-') for f in flags) or 'all'))
    run(['eval_ckpts.py', '-c', run_dir / 'checkpoints', '-o', out, '-d', 'cpu', *flags])
    path, = out.glob('eval_log_*.json')
    log = json.loads(path.read_text())
    return log, log['model_at_step_000002']


def check_resume(out):
    def state(path):
        return torch.load(path, map_location='cpu', pickle_module=dill)['state_dicts']

    kept = out / 'checkpoints/step=000002.ckpt'
    kept_state = state(kept)
    assert 'optimizer' not in kept_state and 'ema_model' in kept_state
    assert 'optimizer' in state(out / 'checkpoints/latest.ckpt')

    # Step 3 has no checkpoint. Resuming again must replace its log entry.
    rows = train('dp', out, ['training.resume=True', 'training.num_updates=3'])
    assert [r['global_step'] for r in rows] == [1, 2, 3]
    for extra in ([], [f"training.desired_ckpt_path='{kept}'"]):
        rows = train('dp', out, ['training.resume=True', 'training.num_updates=4', *extra])
        assert [r['global_step'] for r in rows] == [1, 2, 3, 4]
    train('dp', out, ['training.resume=False'], expected_error='FileExistsError')

    # A missing resume checkpoint must leave the existing training log intact.
    missing = out.parent / 'missing_checkpoint'
    missing.mkdir()
    log_path = missing / 'logs.json.txt'
    log_path.write_text('{"global_step": 8}\n')
    train('dp', missing, ['training.resume=True'], expected_error='FileNotFoundError')
    assert log_path.read_text() == '{"global_step": 8}\n'


def check_evaluation(tmp, pac_metrics):
    log, entry = evaluate(tmp / 'pac_dp', [])
    for mode in ('deterministic', 'stochastic'):
        rate = entry[f'success_rate_{mode}']
        assert 0 <= rate <= 1
        assert log[f'mean_success_rate_{mode}_last_1_checkpoints'] == rate
        assert log[f'best_checkpoint_by_success_rate_{mode}']['step'] == 2
        assert log[f'best_checkpoint_by_test_loss_{mode}']['step'] == 2
        for metric in ('test_loss', 'test_nll_bpd'):
            key = f'{metric}_{mode}'
            assert math.isclose(entry[key], pac_metrics[key], rel_tol=1e-5), (key, entry[key], pac_metrics[key])
    assert 'snr/median' in entry

    _, entry = evaluate(tmp / 'dp', ['--val_only'])
    assert 'test_loss' in entry
    assert 'success_rate' not in entry and 'test_nll_bpd' not in entry
    _, entry = evaluate(tmp / 'dp_dropout', ['--rollouts_only'])
    assert set(entry) == {'success_rate', 'eval_time_sec'}, sorted(entry)

    log, _ = evaluate(tmp / 'dp', ['--rollouts_only', '--override', 'policy.eta=0.0'])
    config = log['eval_config']
    assert config['tag'] == 'eta-0.0' and config['checkpoints'] == [2, 4], config
    rates = [log[f'model_at_step_{step:06d}']['success_rate'] for step in (2, 4)]
    assert log['mean_success_rate_last_2_checkpoints'] == sum(rates) / 2
    assert config['settings']['policy']['eta'] == 0.0
    assert config['settings']['rollouts']['n_test'] == 1
    assert config['settings']['rollouts']['test_start_seed'] == 100000
    assert list((tmp / 'dp/eval_rollouts_only_override_policy.eta=0.0').glob('eval_log_*_eta-0.0.json'))


def test_train_and_evaluate():
    if not LIFT.is_file():
        raise SkipTest(f'missing {LIFT}')
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        logged = {}
        for name, (_, _, expected) in METHODS.items():
            rows = train(name, tmp / name)
            last = logged[name] = rows[-1]
            assert [r['global_step'] for r in rows] == [1, 2]
            for key in expected:
                assert math.isfinite(last[key]), (name, key, last[key])
            print(f'{name}: trained, {len(last)} metrics at step 2')

        pac, bdp = logged['pac_dp'], logged['bdp']
        assert pac['kl_train'] > 0 and bdp['kl_train'] > 0
        assert pac['train_loss (pac_bayes bound)'] > pac['emp_risk_train']
        assert bdp['train_loss (pac_bayes bound)'] == bdp['emp_risk_train']
        check_resume(tmp / 'dp')
        check_evaluation(tmp, pac)


if __name__ == '__main__':
    try:
        test_train_and_evaluate()
    except SkipTest as exc:
        print(f'test_train_and_evaluate: skipped ({exc})')
    else:
        print('test_train_and_evaluate: ok')
