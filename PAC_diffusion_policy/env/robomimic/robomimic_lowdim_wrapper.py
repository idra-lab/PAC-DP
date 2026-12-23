import gym
import numpy as np
from gym.spaces import Box
from robomimic.envs.env_robosuite import EnvRobosuite


class RobomimicLowdimWrapper(gym.Env):
    """Expose Robomimic observations in the same order as the demonstration dataset."""

    def __init__(
        self,
        env: EnvRobosuite,
        obs_keys=('object', 'robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos'),
        init_state=None,
        render_hw=(256, 256),
        render_camera_name='agentview',
    ):
        self.env = env
        self.obs_keys = obs_keys
        self.init_state = init_state
        self.render_hw = render_hw
        self.render_camera_name = render_camera_name
        self.seed_state_map = {}
        self._seed = None

        # Absolute positions and axis-angle rotations can exceed [-1, 1].
        self.action_space = Box(-np.inf, np.inf, shape=(env.action_dimension,), dtype=np.float64)
        obs = self.get_observation()
        self.observation_space = Box(-np.inf, np.inf, shape=obs.shape, dtype=obs.dtype)

    def get_observation(self, obs=None):
        if obs is None:
            obs = self.env.get_observation()
        return np.concatenate([obs[key] for key in self.obs_keys])

    def seed(self, seed=None):
        np.random.seed(seed)
        self._seed = seed

    def reset(self):
        if self.init_state is not None:
            self.env.reset_to({'states': self.init_state})
        elif self._seed is None:
            self.env.reset()
        else:
            seed = self._seed
            if seed in self.seed_state_map:
                self.env.reset_to({'states': self.seed_state_map[seed]})
            else:
                # Robosuite samples initial states from NumPy's global generator.
                np.random.seed(seed)
                self.env.reset()
                self.seed_state_map[seed] = self.env.get_state()['states']
            self._seed = None
        return self.get_observation()

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return self.get_observation(obs), reward, done, info

    def render(self, mode='rgb_array'):
        height, width = self.render_hw
        return self.env.render(mode=mode, height=height, width=width, camera_name=self.render_camera_name)
