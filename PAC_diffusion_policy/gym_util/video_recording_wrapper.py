import gym

from PAC_diffusion_policy.gym_util.video_recorder import VideoRecorder


class VideoRecordingWrapper(gym.Wrapper):
    """Record episodes for which the runner sets a video path."""

    def __init__(self, env, video_recorder: VideoRecorder, steps_per_render=1):
        super().__init__(env)
        self.video_recorder = video_recorder
        self.steps_per_render = steps_per_render
        self.file_path = None

    def reset(self):
        self.video_recorder.stop()
        self.step_count = 1
        return self.env.reset()

    def step(self, action):
        result = self.env.step(action)
        self.step_count += 1
        if self.file_path is not None and self.step_count % self.steps_per_render == 0:
            if self.video_recorder.stream is None:
                self.video_recorder.start(self.file_path)
            self.video_recorder.write_frame(self.env.render(mode='rgb_array'))
        return result

    def render(self, mode='rgb_array'):
        self.video_recorder.stop()
        return self.file_path

    def close(self):
        self.video_recorder.stop()
        self.env.close()
