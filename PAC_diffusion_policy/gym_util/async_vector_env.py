"""Gym 0.21 vector environments with explicit episode resets for policy rollouts."""
import sys

from gym.error import AlreadyPendingCallError
from gym.vector.async_vector_env import AsyncState, AsyncVectorEnv as GymAsyncVectorEnv
from gym.vector.utils import write_to_shared_memory


class AsyncVectorEnv(GymAsyncVectorEnv):
    def __init__(self, env_fns):
        super().__init__(env_fns, worker=_worker)

    def _request(self, indices, command, payloads):
        self._assert_is_running()
        if self._state != AsyncState.DEFAULT:
            raise AlreadyPendingCallError(
                f"Cannot send {command} during {self._state.value}", self._state.value
            )
        if len(indices) != len(payloads):
            raise ValueError("Expected one request per worker")

        for index, data in zip(indices, payloads):
            self.parent_pipes[index].send((command, data))

        # Gym's error handler counts failures across the entire vector.
        successes = [True] * self.num_envs
        results = []
        for index in indices:
            result, successes[index] = self.parent_pipes[index].recv()
            results.append(result)
        self._raise_if_errors(successes)
        return results

    def reset_at(self, indices):
        """Restart only the finished workers, leaving other episodes in progress."""
        self._request(indices, 'reset', [None] * len(indices))
        return [self.observations[i].copy() for i in indices]

    def call_at(self, indices, name, *args):
        return self._request(indices, 'call', [(name, args)] * len(indices))

    def call_each(self, name, args_list):
        return self._request(range(self.num_envs), 'call', [(name, args) for args in args_list])

    def render(self):
        return self.call_at(range(self.num_envs), 'render')


def _worker(index, env_fn, pipe, parent_pipe, shared_memory, error_queue):
    """Use Gym's shared memory protocol without resetting on a terminal step."""
    parent_pipe.close()
    env = env_fn()
    try:
        while True:
            command, data = pipe.recv()
            if command == 'reset':
                obs = env.reset()
                write_to_shared_memory(index, obs, shared_memory, env.observation_space)
                result = None
            elif command == 'step':
                obs, reward, done, info = env.step(data)
                write_to_shared_memory(index, obs, shared_memory, env.observation_space)
                result = (None, reward, done, info)
            elif command == 'call':
                name, args = data
                result = getattr(env, name)(*args)
            elif command == 'seed':
                env.seed(data)
                result = None
            elif command == '_check_observation_space':
                result = data == env.observation_space
            elif command == 'close':
                pipe.send((None, True))
                break
            else:
                raise ValueError(f"Unknown worker command {command}")
            pipe.send((result, True))
    except (KeyboardInterrupt, Exception):
        error_queue.put((index,) + sys.exc_info()[:2])
        pipe.send((None, False))
    finally:
        env.close()
        pipe.close()
