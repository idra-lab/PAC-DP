"""Action-chunk metrics: near-copy fraction, Vendi score, best-of-K and energy score.

Distances are RMS distances ||a - b||_2 / sqrt(D) between flattened normalized chunks, computed in float64.
Training neighbours are taken per episode (distance to its closest window).
"""
import torch


def rms_distances(a, b):
    """(n, m) RMS distances between the rows of a (n, D) and b (m, D), in float64 without the matmul shortcut."""
    a, b = a.double(), b.double()
    return torch.cdist(a, b, compute_mode='donot_use_mm_for_euclid_dist') / a.shape[1] ** 0.5


@torch.no_grad()
def nearest_episodes(queries, ref, ref_episode, n_episodes, batch_size=256):
    """Distances from each query (n, D) to the nearest and second-nearest training episodes.
    ref (m, D) are training chunks, ref_episode (m,) their episode indices in [0, n_episodes)."""
    if n_episodes < 2:
        raise ValueError(f"nearest_episodes needs at least 2 training episodes, not {n_episodes}")
    ref_episode = torch.as_tensor(ref_episode, device=ref.device, dtype=torch.long).unsqueeze(0)
    distances = []
    for i in range(0, len(queries), batch_size):
        d = rms_distances(queries[i:i + batch_size], ref)
        per_episode = torch.full((d.shape[0], n_episodes), float('inf'), device=d.device, dtype=d.dtype)
        per_episode.scatter_reduce_(1, ref_episode.expand(d.shape[0], -1), d, reduce='amin')
        distances.append(per_episode.topk(2, dim=1, largest=False).values)
    return torch.cat(distances).unbind(dim=1)


def near_copy_fraction(d1, d2):
    """Fraction of chunks more than three times closer to one demonstration than to any other."""
    return float((d1 < d2 / 3).double().mean())


def vendi_score(x, bandwidth):
    """Vendi score (Friedman and Dieng, 2023) of the rows of x (K, D) with RBF kernel exp(-d^2 / (2 bandwidth^2))."""
    if bandwidth <= 0:
        raise ValueError(f"the bandwidth must be positive, not {bandwidth}")
    d = rms_distances(x, x)
    kernel = torch.exp(-d ** 2 / (2 * bandwidth ** 2)) / len(x)
    eigenvalues = torch.linalg.eigvalsh(kernel).clamp(min=0)
    eigenvalues = eigenvalues[eigenvalues > 1e-12]
    return float(torch.exp(-(eigenvalues * eigenvalues.log()).sum()))


def spread(x):
    """Mean RMS distance between two different rows of x (K, D), K >= 2."""
    k = len(x)
    if k < 2:
        raise ValueError("spread needs at least 2 samples")
    return float(rms_distances(x, x).sum() / (k * (k - 1)))


def best_of_k(x, y):
    """RMS distance from the closest row of x (K, D) to y (D,)."""
    return float(rms_distances(x, y.unsqueeze(0)).min())


def energy_score(x, y):
    """Energy score (Gneiting and Raftery, 2007) of samples x (K, D) for y (D,); lower is better:
        mean_k d(x_k, y) - 1/2 mean_{k != l} d(x_k, x_l)
    """
    return float(rms_distances(x, y.unsqueeze(0)).mean()) - 0.5 * spread(x)
