"""Tests of PAC_diffusion_policy/common/action_metrics_util.py against brute-force computations.

    python tests/test_action_metrics.py
"""
import math
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import numpy as np
import torch

from PAC_diffusion_policy.common.action_metrics_util import (
    best_of_k, energy_score, near_copy_fraction, nearest_episodes, rms_distances, spread, vendi_score)


def rms(a, b):
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)) / len(a))


def test_rms_distances():
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(5, 7, generator=g), torch.randn(4, 7, generator=g)
    d = rms_distances(a, b)
    assert d.dtype == torch.float64 and d.shape == (5, 4)
    for i in range(5):
        for j in range(4):
            assert abs(float(d[i, j]) - rms(a[i], b[j])) < 1e-12
    assert float(rms_distances(a, a).diagonal().abs().max()) == 0.0


def test_nearest_episodes_brute_force():
    g = torch.Generator().manual_seed(1)
    ref = torch.randn(60, 6, generator=g)
    episodes = torch.randint(0, 7, (60,), generator=g)
    episodes[:7] = torch.arange(7)                      # every episode has a window
    queries = torch.randn(25, 6, generator=g)
    d1, d2 = nearest_episodes(queries, ref, episodes, 7, batch_size=8)
    for i in range(len(queries)):
        per_episode = sorted(min(rms(queries[i], ref[j]) for j in range(60) if int(episodes[j]) == e)
                             for e in range(7))
        assert abs(float(d1[i]) - per_episode[0]) < 1e-12
        assert abs(float(d2[i]) - per_episode[1]) < 1e-12
    d1, _ = nearest_episodes(ref[10:11], ref, episodes, 7)
    assert float(d1[0]) == 0.0
    try:
        nearest_episodes(queries, ref, torch.zeros(60, dtype=torch.long), 1)
        raise AssertionError("one episode must be rejected")
    except ValueError:
        pass


def test_near_copy_fraction():
    d1 = torch.tensor([0.0, 0.5, 1.0, 1.5])
    d2 = torch.full_like(d1, 3.0)
    assert near_copy_fraction(d1, d2) == 0.5  # Exactly three times closer does not count.


def vendi_reference(x, h):
    x = x.double().numpy()
    d = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).mean(-1))
    k = np.exp(-d ** 2 / (2 * h ** 2)) / len(x)
    ev = np.linalg.eigvalsh(k)
    ev = ev[ev > 1e-12]
    return float(np.exp(-(ev * np.log(ev)).sum()))


def test_vendi_score():
    g = torch.Generator().manual_seed(2)
    same = torch.randn(1, 10, generator=g).repeat(32, 1)
    assert abs(vendi_score(same, 0.1) - 1.0) < 1e-9          # all coincide: 1
    far = 1e3 * torch.eye(16, 16)                            # far apart relative to h: K
    assert abs(vendi_score(far, 0.1) - 16.0) < 1e-6
    x = torch.randn(32, 10, generator=g)
    for h in (0.3, 1.0, 3.0):
        assert abs(vendi_score(x, h) - vendi_reference(x, h)) < 1e-8
    assert abs(vendi_score(x[torch.randperm(32, generator=g)], 1.0) - vendi_score(x, 1.0)) < 1e-8
    # a larger bandwidth counts fewer distinct samples
    assert vendi_score(x, 0.3) > vendi_score(x, 1.0) > vendi_score(x, 3.0) >= 1.0
    # two tight clusters far apart: about 2
    two = torch.cat([torch.zeros(16, 4), torch.full((16, 4), 100.0)]) + 1e-3 * torch.randn(32, 4, generator=g)
    assert abs(vendi_score(two, 1.0) - 2.0) < 1e-3
    try:
        vendi_score(x, 0.0)
        raise AssertionError("a zero bandwidth must be rejected")
    except ValueError:
        pass


def test_spread_best_of_k_energy_score():
    g = torch.Generator().manual_seed(3)
    x, y = torch.randn(8, 5, generator=g), torch.randn(5, generator=g)
    pairs = [rms(x[i], x[j]) for i in range(8) for j in range(8) if i != j]
    to_y = [rms(x[i], y) for i in range(8)]
    assert abs(spread(x) - sum(pairs) / len(pairs)) < 1e-12
    assert abs(best_of_k(x, y) - min(to_y)) < 1e-12
    assert abs(energy_score(x, y) - (sum(to_y) / 8 - 0.5 * sum(pairs) / len(pairs))) < 1e-12
    assert abs(energy_score(y.repeat(4, 1), y)) < 1e-12      # every sample on the observation: 0


def test_energy_score_rewards_the_right_spread():
    # y ~ N(0, I); collapsed, calibrated N(0, I) and over-dispersed N(0, 9 I) predictors
    g = torch.Generator().manual_seed(4)
    d, k, n = 2, 32, 400                                  # low dimension: best_of_k rewards any spread
    scores = {"collapsed": [], "calibrated": [], "overdispersed": []}
    best = {"collapsed": [], "calibrated": [], "overdispersed": []}
    for _ in range(n):
        y = torch.randn(d, generator=g)
        samples = {"collapsed": torch.zeros(k, d) + 1e-6 * torch.randn(k, d, generator=g),
                   "calibrated": torch.randn(k, d, generator=g),
                   "overdispersed": 3 * torch.randn(k, d, generator=g)}
        for name, x in samples.items():
            scores[name].append(energy_score(x, y))
            best[name].append(best_of_k(x, y))
    es = {name: float(np.mean(v)) for name, v in scores.items()}
    bk = {name: float(np.mean(v)) for name, v in best.items()}
    assert es["calibrated"] < es["collapsed"] and es["calibrated"] < es["overdispersed"], es
    assert bk["overdispersed"] < bk["collapsed"], bk


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print(f'{name}: ok')
