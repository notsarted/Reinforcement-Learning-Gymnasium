import os
import sys
import argparse

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecVideoRecorder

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


def make_video_env(env_name: str, seed: int):
    if env_name == "original":
        return make_vec_breakout_env(n_envs=1, seed=seed, render_mode="rgb_array")
    elif env_name == "reward":
        return make_vec_breakout_env(
            n_envs=1, seed=seed, render_mode="rgb_array"
        )
    elif env_name == "noise":
        return make_vec_breakout_env_noisy(
            n_envs=1, seed=seed, render_mode="rgb_array"
        )
    elif env_name == "reward_noise":
        return make_vec_breakout_env_noisy(
            n_envs=1, seed=seed, render_mode="rgb_array"
        )
    else:
        raise ValueError(f"Unknown env: {env_name}")

def parse_args():
    parser = argparse.ArgumentParser(description="Record Breakout episodes to video")
    parser.add_argument(
        "--env",
        type=str,
        choices=["original", "reward", "noise", "reward_noise"],
        required=True,
        help="Which environment to record",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=3,
        help="Number of episodes to record",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=5000,
        help="Max steps per episode (video_length)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=456,
        help="Base seed for envs",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=None,
        help="Output videos folder (default: ./videos)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    experiment_name = get_experiment_name(args.env)

    model_dir = os.path.join(ROOT_DIR, "models", experiment_name)
    candidate_names = [
        f"{experiment_name}_2500000M.zip",
    ]

    model_path = None
    for name in candidate_names:
        p = os.path.join(model_dir, name)
        if os.path.exists(p):
            model_path = p
            break

    if model_path is None:
        raise FileNotFoundError(f"No model found in {model_dir}")

    if args.outdir is None:
        video_folder = os.path.join(ROOT_DIR, "videos")
    else:
        video_folder = args.outdir

    os.makedirs(video_folder, exist_ok=True)

    print(f"Env:        {args.env}")
    print(f"Experiment: {experiment_name}")
    print(f"Model:      {model_path}")
    print(f"Episodes:   {args.episodes}")
    print(f"Videos dir: {os.path.abspath(video_folder)}")

    model = PPO.load(model_path)

    for ep in range(1, args.episodes + 1):
        env = make_video_env(args.env, seed=args.seed + ep)

        env = VecVideoRecorder(
            env,
            video_folder=video_folder,
            record_video_trigger=lambda step: step == 0,
            video_length=args.max_steps,
            name_prefix=f"{experiment_name}_ep{ep}",
        )

        obs = env.reset()
        done = False
        steps = 0

        while not done and steps < args.max_steps:
            action, _states = model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = env.step(action)
            done = bool(dones[0])
            steps += 1

        env.close()
        print(
            f"Recorded episode {ep}: {steps} steps, "
            f"saved with prefix {experiment_name}_ep{ep}\n"
        )


if __name__ == "__main__":
    main()