import os
import numpy as np
import gymnasium as gym
import ale_py
from gymnasium import spaces
from gymnasium.wrappers import GrayscaleObservation, ResizeObservation

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    VecFrameStack,
    VecTransposeImage,
)

# Registar os envs Atari no Gymnasium
gym.register_envs(ale_py)


class AddChannelDim(gym.ObservationWrapper):
    """
    Converte (H, W) -> (H, W, 1) depois do grayscale+resize.
    """

    def __init__(self, env):
        super().__init__(env)
        obs_space = env.observation_space
        assert len(obs_space.shape) == 2, f"Expected (H, W), got {obs_space.shape}"
        h, w = obs_space.shape
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(h, w, 1),
            dtype=obs_space.dtype,
        )

    def observation(self, observation):
        return np.expand_dims(observation, axis=-1)


class FireOnLifeLossWrapper(gym.Wrapper):
    """
    Garante que:
    - Após reset, é enviada a ação FIRE para lançar a primeira bola.
    - Sempre que se perde uma vida (mas ainda não é game over),
      envia FIRE automaticamente para lançar a próxima bola.

    Isto evita estados "mortos" sem bola em que o env nunca termina.
    """

    def __init__(self, env):
        super().__init__(env)
        meanings = env.unwrapped.get_action_meanings()
        assert "FIRE" in meanings, "This wrapper only works for envs with a FIRE action."
        self.fire_action = meanings.index("FIRE")
        self.lives = None  # número de vidas atual

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.lives = info.get("lives", None)

        # Lançar primeira bola com FIRE
        obs, _, terminated, truncated, info = self.env.step(self.fire_action)
        self.lives = info.get("lives", self.lives)

        # Se por algum motivo terminar logo, faz reset outra vez
        if terminated or truncated:
            obs, info = self.env.reset(**kwargs)
            self.lives = info.get("lives", None)

        return obs, info

    def step(self, action):
        # passo normal
        obs, reward, terminated, truncated, info = self.env.step(action)
        lives = info.get("lives", self.lives)

        # Se perdeu uma vida mas ainda não é game over, precisamos de FIRE
        if (
            self.lives is not None
            and lives is not None
            and lives < self.lives
            and not (terminated or truncated)
        ):
            # lança próxima bola com FIRE
            obs2, r2, term2, trunc2, info2 = self.env.step(self.fire_action)
            obs = obs2
            reward = reward + r2
            terminated = terminated or term2
            truncated = truncated or trunc2
            info = info2
            lives = info.get("lives", lives)

        self.lives = lives
        return obs, reward, terminated, truncated, info


def make_single_breakout_env(seed: int | None = None, render_mode=None):
    """
    Cria um único env Breakout com:
    - FireOnLifeLoss (FIRE no reset + depois de cada vida perdida)
    - Monitor (episódios e rewards)
    - Grayscale + resize 84x84
    - Canal extra -> (84,84,1)
    """
    env = gym.make("ALE/Breakout-v5", render_mode=render_mode)

    if seed is not None:
        env.reset(seed=seed)

    env = FireOnLifeLossWrapper(env)
    env = Monitor(env)
    env = GrayscaleObservation(env, keep_dim=False)
    env = ResizeObservation(env, (84, 84))
    env = AddChannelDim(env)

    return env


def make_vec_breakout_env(
    n_envs: int = 1,
    seed: int | None = 0,
    render_mode=None,
):
    """
    Cria VecEnv de Breakout pronto para PPO CnnPolicy:
    - n_envs em paralelo
    - frame stack 4 (H,W,4)
    - transpose para (4,H,W)
    """

    def make_env_fn(idx: int):
        def _thunk():
            env_seed = None if seed is None else seed + idx
            return make_single_breakout_env(seed=env_seed, render_mode=render_mode)

        return _thunk

    env_fns = [make_env_fn(i) for i in range(n_envs)]
    vec_env = DummyVecEnv(env_fns)
    vec_env = VecFrameStack(vec_env, n_stack=4, channels_order="last")
    vec_env = VecTransposeImage(vec_env)
    return vec_env