import gymnasium as gym

from envs.breakout_reward_shaped import make_single_breakout_reward_env
from envs.breakout_noisy import StickyActionWrapper, ObservationNoiseWrapper
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecTransposeImage


def make_single_breakout_reward_noisy_env(
    seed: int | None = None, 
    render_mode=None,
    life_penalty: float = -2.0,
    step_penalty: float = -0.001,
    combo_scale: float = 0.05,
    top_combo_threshold: int = 8,
    top_bonus: float = 0.5,
    sticky_prob: float = 0.25,
    noise_std: float = 10.0,
):
    """
    Reward shaping + sticky actions + observation noise.
    Reaproveita o single env reward_shaped e acrescenta noise.
    """
    env = make_single_breakout_reward_env(
        seed=seed,
        render_mode=render_mode,
        life_penalty=life_penalty,
        step_penalty=step_penalty,
        combo_scale=combo_scale,
        top_combo_threshold=top_combo_threshold,
        top_bonus=top_bonus,
    )
    env = StickyActionWrapper(env, sticky_prob=sticky_prob)
    env = ObservationNoiseWrapper(env, noise_std=noise_std)
    return env


def make_vec_breakout_env_reward_noisy(
    n_envs: int = 1,
    seed: int | None = 0,
    render_mode=None,
    life_penalty: float = -2.0,
    step_penalty: float = -0.001,
    combo_scale: float = 0.05,
    top_combo_threshold: int = 8,
    top_bonus: float = 0.5,
    sticky_prob: float = 0.25,
    noise_std: float = 10.0,
):
    def make_env_fn(idx: int):
        def _thunk():
            env_seed = None if seed is None else seed + idx
            return make_single_breakout_reward_noisy_env(
                seed=env_seed,
                render_mode=render_mode,
                life_penalty=life_penalty,
                step_penalty=step_penalty,
                combo_scale=combo_scale,
                top_combo_threshold=top_combo_threshold,
                top_bonus=top_bonus,
                sticky_prob=sticky_prob,
                noise_std=noise_std,
            )

        return _thunk

    env_fns = [make_env_fn(i) for i in range(n_envs)]
    vec_env = DummyVecEnv(env_fns)
    vec_env = VecFrameStack(vec_env, n_stack=4, channels_order="last")
    vec_env = VecTransposeImage(vec_env)
    return vec_env