import numpy as np
import gymnasium as gym

from envs.breakout_base import make_single_breakout_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecTransposeImage


class StickyActionWrapper(gym.Wrapper):
    """
    Sticky actions: com probabilidade sticky_prob, repete a ação anterior
    em vez da ação corrente. Inspira-se no benchmark Atari (Machado et al).

    Isto introduz ruído na dinâmica, dificultando o controlo perfeito.
    """

    def __init__(self, env, sticky_prob: float = 0.25):
        super().__init__(env)
        assert 0.0 <= sticky_prob <= 1.0
        self.sticky_prob = sticky_prob
        self.last_action = None

    def reset(self, **kwargs):
        self.last_action = None
        return self.env.reset(**kwargs)

    def step(self, action):
        if self.last_action is None:
            chosen_action = action
        else:
            if np.random.rand() < self.sticky_prob:
                chosen_action = self.last_action
            else:
                chosen_action = action

        self.last_action = chosen_action
        return self.env.step(chosen_action)


class ObservationNoiseWrapper(gym.ObservationWrapper):
    """
    Adiciona ruído gaussiano às observações (após preprocess base).
    """

    def __init__(self, env, noise_std: float = 10.0):
        super().__init__(env)
        self.noise_std = noise_std

    def observation(self, observation):
        if self.noise_std <= 0:
            return observation

        noise = np.random.normal(
            loc  = 0.0,
            scale= self.noise_std,
            size = observation.shape,
        )

        noisy = observation.astype(np.float32) + noise
        noisy = np.clip(noisy, 0, 255).astype(observation.dtype)
        return noisy


def make_single_breakout_noisy_env(
    seed: int | None = None,
    render_mode=None,
    sticky_prob: float = 0.25,
    noise_std: float = 10.0,
):
    """
    Base Breakout + sticky actions + observation noise.
    Reaproveita TODA a lógica correta do make_single_breakout_env
    (FireOnLifeLoss, Monitor, grayscale, resize, etc).
    """
    env = make_single_breakout_env(seed=seed, render_mode=render_mode)
    env = StickyActionWrapper(env, sticky_prob=sticky_prob)
    env = ObservationNoiseWrapper(env, noise_std=noise_std)
    return env


def make_vec_breakout_env_noisy(
    n_envs: int = 1,
    seed: int | None = 0,
    render_mode=None,
    sticky_prob: float = 0.25,
    noise_std: float = 10.0,
):
    def make_env_fn(idx: int):
        def _thunk():
            env_seed = None if seed is None else seed + idx
            return make_single_breakout_noisy_env(
                seed=env_seed,
                render_mode=render_mode,
                sticky_prob=sticky_prob,
                noise_std=noise_std,
            )

        return _thunk

    env_fns = [make_env_fn(i) for i in range(n_envs)]
    vec_env = DummyVecEnv(env_fns)
    vec_env = VecFrameStack(vec_env, n_stack=4, channels_order="last")
    vec_env = VecTransposeImage(vec_env)
    return vec_env