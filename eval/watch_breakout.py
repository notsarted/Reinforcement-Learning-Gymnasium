import os
import sys
import time
import argparse

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from stable_baselines3 import PPO
from envs.breakout_base import make_vec_breakout_env
from envs.breakout_reward_shaped import make_vec_breakout_env_reward
from envs.breakout_noisy import make_vec_breakout_env_noisy
from envs.breakout_reward_noisy import make_vec_breakout_env_reward_noisy


def get_experiment_name(env_name: str) -> str:
    if env_name == "original":
        return "ppo_breakout_original"
    elif env_name == "reward":
        return "ppo_breakout_reward_shaped"
    elif env_name == "noise":
        return "ppo_breakout_noisy"
    elif env_name == "reward_noise":
        return "ppo_breakout_reward_noisy"
    else:
        raise ValueError(f"Unknown env: {env_name}")


def make_watch_env(env_name: str, seed: int):
    if env_name == "original":
        return make_vec_breakout_env(n_envs=1, seed=seed, render_mode="human")
    elif env_name == "reward":
        # ver o agente treinado em shaping a jogar no env base
        return make_vec_breakout_env(n_envs=1, seed=seed, render_mode="human")
    elif env_name == "noise":
        return make_vec_breakout_env_noisy(n_envs=1, seed=seed, render_mode="human")
    elif env_name == "reward_noise":
        # reward+noise → ver no env noisy sem shaping extra
        return make_vec_breakout_env_noisy(n_envs=1, seed=seed, render_mode="human")
    else:
        raise ValueError(f"Unknown env: {env_name}")

def parse_args():
    parser = argparse.ArgumentParser(description="Watch PPO agent playing Breakout")
    parser.add_argument(
        "--env",
        type=str,
        choices=["original", "reward", "noise", "reward_noise"],
        required=True,
        help="Which environment to watch",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=123,
        help="Seed for the env",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.01,
        help="Sleep per step (controls visual speed)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    experiment_name = get_experiment_name(args.env)

    model_dir = os.path.join(ROOT_DIR, "models", experiment_name)
    candidate_names = [
        f"{experiment_name}_500k.zip",
    ]

    model_path = None
    for name in candidate_names:
        p = os.path.join(model_dir, name)
        if os.path.exists(p):
            model_path = p
            break

    if model_path is None:
        raise FileNotFoundError(f"No model found in {model_dir}")

    print(f"Env:        {args.env}")
    print(f"Experiment: {experiment_name}")
    print(f"Model:      {model_path}")

    env = make_watch_env(args.env, seed=args.seed)
    model = PPO.load(model_path)

    ep = 0
    try:
        while True:
            ep += 1
            obs = env.reset()
            done = False
            ep_reward = 0.0
            steps = 0

            while not done:
                action, _states = model.predict(obs, deterministic=True)
                obs, rewards, dones, infos = env.step(action)
                ep_reward += float(rewards[0])
                done = bool(dones[0])
                steps += 1
                if args.sleep > 0:
                    time.sleep(args.sleep)

            print(
                f"Episode {ep}: finished in {steps} steps, "
                f"reward = {ep_reward:.2f}"
            )

    except KeyboardInterrupt:
        print("\nStopping watch (Ctrl+C).")
    finally:
        env.close()


if __name__ == "__main__":
    main()