import wandb

from PAC_diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv
from PAC_diffusion_policy.env.pusht.pymunk_keypoint_manager import generate_keypoint_map
from PAC_diffusion_policy.env_runner.base_lowdim_runner import BaseLowdimRunner
from PAC_diffusion_policy.policy.base_pac_policy import score_suffix


class PushTKeypointsRunner(BaseLowdimRunner):
    def __init__(
        self, output_dir, keypoint_visible_rate=1.0, n_train=10, n_train_vis=3, train_start_seed=0,
        n_test=22, n_test_vis=6, legacy_test=False, test_start_seed=10000, max_steps=200,
        n_obs_steps=8, n_action_steps=8, n_latency_steps=0, fps=10, crf=22, agent_keypoints=False,
        past_action=False, tqdm_interval_sec=5.0, n_envs=None,
    ):
        keypoints = generate_keypoint_map(agent_keypoints)

        def make_env():
            return PushTKeypointsEnv(
                legacy=legacy_test,
                keypoint_visible_rate=keypoint_visible_rate,
                agent_keypoints=agent_keypoints,
                local_keypoint_map=keypoints,
            )

        train_starts = [(train_start_seed + i, None) for i in range(n_train)]
        super().__init__(
            output_dir, make_env, train_starts, n_train_vis=n_train_vis, n_test=n_test,
            n_test_vis=n_test_vis, test_start_seed=test_start_seed, max_steps=max_steps,
            n_obs_steps=n_obs_steps, n_action_steps=n_action_steps, n_latency_steps=n_latency_steps,
            fps=fps, crf=crf, past_action=past_action, tqdm_interval_sec=tqdm_interval_sec, n_envs=n_envs,
        )

    def _policy_obs(self, obs):
        # The second half is a visibility mask. The policy consumes the coordinates only.
        return obs[..., :obs.shape[-1] // 2]

    def run(self, policy, stochastic=False):
        suffix = score_suffix(policy, stochastic)
        scores, videos = self._run_batches(policy, stochastic, suffix)
        log = self._mean_scores(scores, suffix)
        for episode, score, video in zip(self.episodes, scores, videos):
            log[f'{episode.split}/sim_max_reward_{episode.seed}{suffix}'] = score
            if video is not None:
                log[f'{episode.split}/sim_video_{episode.seed}{suffix}'] = wandb.Video(video, format='mp4')
        return log
