import gymnasium as gym

from envs.breakout_base import make_single_breakout_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecTransposeImage


class RewardShapingWrapper(gym.Wrapper):
    """
    Reward shaping para Breakout:

    - life_penalty: penalização extra quando se perde uma vida
    - step_penalty: penalização pequena por passo (para incentivar eficiência)
    - combo bonus: bónus crescente por hits consecutivos (reward > 0 em steps seguidos)
    - top bonus (heurístico): bónus extra quando o combo fica longo, a servir como proxy
      de situações onde a bola está a "fritar" lá em cima nos tijolos.

    Não altera observações nem terminação, só o reward.
    """

    def __init__(
        self,
        env,
        life_penalty: float = -2.0,
        step_penalty: float = -0.001,
        combo_scale: float = 0.05,
        top_combo_threshold: int = 8,
        top_bonus: float = 0.5,
    ):
        super().__init__(env)
        self.life_penalty = life_penalty
        self.step_penalty = step_penalty
        self.combo_scale = combo_scale
        self.top_combo_threshold = top_combo_threshold
        self.top_bonus = top_bonus

        self.prev_lives = None
        self.combo_hits = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.prev_lives = info.get("lives", None)
        self.combo_hits = 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        lives = info.get("lives", self.prev_lives)

        env_reward = reward
        shaped_reward = env_reward

        # 1) penalização por perda de vida (mas não contamos se for já game over)
        life_lost = (
            self.prev_lives is not None
            and lives is not None
            and lives < self.prev_lives
            and not (terminated or truncated)
        )
        if life_lost:
            shaped_reward += self.life_penalty

        # 2) step penalty leve em todos os passos (se configurado)
        if self.step_penalty != 0.0:
            shaped_reward += self.step_penalty

        # 3) combo de hits consecutivos (env_reward > 0 → acertou tijolo)
        if env_reward > 0:
            self.combo_hits += 1
            shaped_reward += self.combo_scale * self.combo_hits
        else:
            self.combo_hits = 0

        # 4) "top bonus" heurístico:
        # se o combo ficar longo (>= threshold) e ainda não perdemos vida neste step,
        # assumimos que está numa sequência forte (possível bola em cima)
        if self.combo_hits >= self.top_combo_threshold and not life_lost:
            shaped_reward += self.top_bonus

        self.prev_lives = lives
        return obs, shaped_reward, terminated, truncated, info


def make_single_breakout_reward_env(
    seed: int | None = None,
    render_mode=None,
    life_penalty: float = -2.0,
    step_penalty: float = -0.001,
    combo_scale: float = 0.05,
    top_combo_threshold: int = 8,
    top_bonus: float = 0.5,
):
    """
    Igual ao make_single_breakout_env do original,
    mas com RewardShapingWrapper por cima.
    """
    env = make_single_breakout_env(seed=seed, render_mode=render_mode)
    env = RewardShapingWrapper(
        env,
        life_penalty=life_penalty,
        step_penalty=step_penalty,
        combo_scale=combo_scale,
        top_combo_threshold=top_combo_threshold,
        top_bonus=top_bonus,
    )
    return env


def make_vec_breakout_env_reward(
    n_envs: int = 1,
    seed: int | None = 0,
    render_mode=None,
    life_penalty: float = -2.0,
    step_penalty: float = -0.001,
    combo_scale: float = 0.05,
    top_combo_threshold: int = 8,
    top_bonus: float = 0.5,
):
    """
    Versão vectorizada para treino, exatamente como no original,
    mas com reward shaping ativado.
    """

    def make_env_fn(idx: int):
        def _thunk():
            env_seed = None if seed is None else seed + idx
            return make_single_breakout_reward_env(
                seed=env_seed,
                render_mode=render_mode,
                life_penalty=life_penalty,
                step_penalty=step_penalty,
                combo_scale=combo_scale,
                top_combo_threshold=top_combo_threshold,
                top_bonus=top_bonus,
            )

        return _thunk

    env_fns = [make_env_fn(i) for i in range(n_envs)]
    vec_env = DummyVecEnv(env_fns)
    vec_env = VecFrameStack(vec_env, n_stack=4, channels_order="last")
    vec_env = VecTransposeImage(vec_env)
    return vec_env