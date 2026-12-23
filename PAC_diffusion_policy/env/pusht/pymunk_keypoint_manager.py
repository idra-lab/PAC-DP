"""Generate PushT keypoints in body coordinates and transform them for each observation."""

import numpy as np
import pygame
import pymunk
from skimage.transform import AffineTransform

from PAC_diffusion_policy.env.pusht.pusht_env import PushTEnv
from PAC_diffusion_policy.env.pusht.pymunk_override import DrawOptions


def farthest_point_sampling(points, n_points, init_idx):
    """Add the point farthest from its nearest selected neighbour."""
    chosen = [points[init_idx]]
    distances = np.full(len(points), np.inf)
    for _ in range(n_points - 1):
        distances = np.minimum(distances, np.linalg.norm(points - chosen[-1], axis=1))
        chosen.append(points[np.argmax(distances)])
    return np.array(chosen)


def body_transform(body):
    return AffineTransform(translation=tuple(body.position), rotation=body.angle)


def generate_keypoint_map(agent_keypoints=False):
    """Sample the same local landmarks as the PushT demonstration generator."""
    env = PushTEnv()
    rng = np.random.default_rng(0)
    size = env.window_size
    keypoints = {}
    objects = [('block', 9)]
    if agent_keypoints:
        objects.append(('agent', 3))

    for name, count in objects:
        # Draw one body at a time so the mask contains only its pixels.
        env.space = pymunk.Space()
        body = env.add_tee()[0] if name == 'block' else env.add_circle()
        canvas = pygame.Surface((size, size))
        canvas.fill('white')
        env.space.debug_draw(DrawOptions(canvas))
        image = pygame.surfarray.array3d(canvas).transpose(1, 0, 2)
        y, x = np.nonzero((image != 255).any(axis=-1))
        local = body_transform(body).inverse(np.column_stack((x, y)))
        points = farthest_point_sampling(local, count, rng.choice(len(local)))
        keypoints[name] = points + rng.uniform(size=points.shape)

    return keypoints
