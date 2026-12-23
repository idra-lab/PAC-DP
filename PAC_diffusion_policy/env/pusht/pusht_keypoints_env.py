import numpy as np
from gym import spaces

from PAC_diffusion_policy.env.pusht.pusht_env import PushTEnv
from PAC_diffusion_policy.env.pusht.pymunk_keypoint_manager import body_transform, generate_keypoint_map


class PushTKeypointsEnv(PushTEnv):
    """Block landmarks and agent coordinates followed by a per-coordinate visibility mask."""

    def __init__(
        self,
        legacy=False,
        *,
        render_size=96,
        keypoint_visible_rate=1.0,
        agent_keypoints=False,
        reset_to_state=None,
        render_action=True,
        local_keypoint_map=None,
    ):
        super().__init__(
            legacy=legacy,
            render_size=render_size,
            reset_to_state=reset_to_state,
            render_action=render_action,
        )
        if local_keypoint_map is None:
            local_keypoint_map = generate_keypoint_map(agent_keypoints)
        self.local_keypoint_map = local_keypoint_map
        self.keypoint_visible_rate = keypoint_visible_rate
        self.agent_keypoints = agent_keypoints

        n_coords = local_keypoint_map['block'].size
        n_coords += local_keypoint_map['agent'].size if agent_keypoints else 2
        high = np.ones(2 * n_coords, dtype=np.float64)
        high[:n_coords] = self.window_size
        self.observation_space = spaces.Box(low=np.zeros_like(high), high=high, dtype=high.dtype)

    def _get_obs(self):
        points = body_transform(self.block)(self.local_keypoint_map['block'])
        if self.agent_keypoints:
            agent = body_transform(self.agent)(self.local_keypoint_map['agent'])
            points = np.concatenate([points, agent])

        visible = self.np_random.random(len(points)) < self.keypoint_visible_rate
        coords = points.ravel()
        mask = np.repeat(visible, 2)
        if not self.agent_keypoints:
            coords = np.concatenate([coords, self.agent.position])
            mask = np.concatenate([mask, [True, True]])
        return np.concatenate([coords, mask])
