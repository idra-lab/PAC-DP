import cv2
import gym
from gym import spaces
import numpy as np
import pygame
import pymunk
from pymunk.pygame_util import to_pygame
from pymunk.vec2d import Vec2d
from shapely.geometry import MultiPolygon, Polygon

from PAC_diffusion_policy.env.pusht.pymunk_override import DrawOptions


def pymunk_to_shapely(body, shapes):
    return MultiPolygon([
        Polygon([body.local_to_world(v) for v in shape.get_vertices()])
        for shape in shapes
    ])


class PushTEnv(gym.Env):
    metadata = {"render.modes": ["human", "rgb_array"], "video.frames_per_second": 10}
    reward_range = (0., 1.)
    window_size = 512
    sim_hz = 100
    control_hz = metadata['video.frames_per_second']
    success_threshold = 0.95
    k_p, k_v = 100, 20

    def __init__(self, legacy=False, *, render_action=True, render_size=96, reset_to_state=None):
        self.seed()
        self.legacy = legacy
        self.render_action = render_action
        self.render_size = render_size
        self.reset_to_state = reset_to_state
        self.window = None
        self.latest_action = None

        # Agent XY, block XY and block angle.
        self.observation_space = spaces.Box(
            low=np.zeros(5), high=np.array([self.window_size] * 4 + [2 * np.pi]), dtype=np.float64
        )
        self.action_space = spaces.Box(0, self.window_size, shape=(2,), dtype=np.float64)

    def seed(self, seed=None):
        if seed is None:
            seed = np.random.randint(0, 25536)
        self._seed = seed
        self.np_random = np.random.default_rng(seed)

    def reset(self):
        self._setup()
        self.latest_action = None
        state = self.reset_to_state
        if state is None:
            # RandomState reproduces the initial poses of the original PushT benchmark.
            rng = np.random.RandomState(self._seed)
            state = [
                rng.randint(50, 450), rng.randint(50, 450),
                rng.randint(100, 400), rng.randint(100, 400),
                rng.randn() * 2 * np.pi - np.pi,
            ]
        self._set_state(state)
        return self._get_obs()

    def _set_state(self, state):
        self.agent.position = tuple(state[:2])
        # Rotation about the centre of mass shifts the block origin in legacy data.
        if self.legacy:
            self.block.position = tuple(state[2:4])
            self.block.angle = state[4]
        else:
            self.block.angle = state[4]
            self.block.position = tuple(state[2:4])
        self.space.step(1.0 / self.sim_hz)

    def step(self, action):
        dt = 1.0 / self.sim_hz
        self.n_contact_points = 0
        n_steps = self.sim_hz // self.control_hz
        if action is not None:
            self.latest_action = action
            for _ in range(n_steps):
                acceleration = (self.k_p * (action - self.agent.position)
                                + self.k_v * (Vec2d(0, 0) - self.agent.velocity))
                self.agent.velocity += acceleration * dt
                self.space.step(dt)

        block = pymunk_to_shapely(self.block, self.block_shapes)
        coverage = self.goal_geom.intersection(block).area / self.goal_geom.area
        reward = np.clip(coverage / self.success_threshold, 0, 1)
        done = coverage > self.success_threshold
        info = {
            'pos_agent': np.array(self.agent.position),
            'vel_agent': np.array(self.agent.velocity),
            'block_pose': np.array([*self.block.position, self.block.angle]),
            'goal_pose': self.goal_pose,
            'n_contacts': int(np.ceil(self.n_contact_points / n_steps)),
        }
        return self._get_obs(), reward, done, info

    def _get_obs(self):
        return np.array([*self.agent.position, *self.block.position, self.block.angle % (2 * np.pi)])

    def render(self, mode='rgb_array'):
        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill('white')
        for shape in self.block_shapes:
            points = [to_pygame(self.goal_body.local_to_world(v), canvas) for v in shape.get_vertices()]
            pygame.draw.polygon(canvas, pygame.Color('LightGreen'), points)
        self.space.debug_draw(DrawOptions(canvas))

        if mode == 'human':
            if self.window is None:
                pygame.display.init()
                self.window = pygame.display.set_mode(canvas.get_size())
            self.window.blit(canvas, (0, 0))
            pygame.event.pump()
            pygame.display.update()

        img = pygame.surfarray.array3d(canvas).transpose(1, 0, 2)
        img = cv2.resize(img, (self.render_size, self.render_size))
        if self.render_action and self.latest_action is not None:
            coord = (np.asarray(self.latest_action) / self.window_size * self.render_size).astype(np.int32)
            cv2.drawMarker(
                img, coord, color=(255, 0, 0), markerType=cv2.MARKER_CROSS,
                markerSize=max(1, int(8 / 96 * self.render_size)), thickness=max(1, self.render_size // 96),
            )
        return img

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            self.window = None

    def _handle_collision(self, arbiter, space, data):
        self.n_contact_points += len(arbiter.contact_point_set.points)

    def _setup(self):
        self.space = pymunk.Space()
        self.space.gravity = 0, 0
        self.space.damping = 0
        for start, end in [
            ((5, 506), (5, 5)),
            ((5, 5), (506, 5)),
            ((506, 5), (506, 506)),
            ((5, 506), (506, 506)),
        ]:
            wall = pymunk.Segment(self.space.static_body, start, end, 2)
            wall.color = pygame.Color('LightGray')
            self.space.add(wall)

        self.agent = self.add_circle()
        self.block, self.block_shapes = self.add_tee()
        self.goal_pose = np.array([256, 256, np.pi / 4])
        self.goal_body = pymunk.Body(body_type=pymunk.Body.STATIC)
        self.goal_body.position = tuple(self.goal_pose[:2])
        self.goal_body.angle = self.goal_pose[2]
        self.goal_geom = pymunk_to_shapely(self.goal_body, self.block_shapes)

        handler = self.space.add_collision_handler(0, 0)
        handler.post_solve = self._handle_collision
        self.n_contact_points = 0

    def add_circle(self):
        body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        body.position = (256, 400)
        shape = pymunk.Circle(body, 15)
        shape.color = pygame.Color('RoyalBlue')
        self.space.add(body, shape)
        return body

    def add_tee(self):
        bar = [(-60, 30), (60, 30), (60, 0), (-60, 0)]
        stem = [(-15, 30), (-15, 120), (15, 120), (15, 30)]
        # The original PushT dynamics use the bar's inertia for both pieces.
        inertia = 2 * pymunk.moment_for_poly(1, vertices=bar)
        body = pymunk.Body(1, inertia)
        # Keep polygon order fixed for reproducible intersection areas.
        shapes = (pymunk.Poly(body, bar), pymunk.Poly(body, stem))
        for shape in shapes:
            shape.color = pygame.Color('LightSlateGray')
        body.center_of_gravity = (shapes[0].center_of_gravity + shapes[1].center_of_gravity) / 2
        body.position = (256, 300)
        body.angle = 0
        self.space.add(body, *shapes)
        return body, shapes
