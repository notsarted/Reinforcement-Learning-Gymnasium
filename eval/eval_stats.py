import os
import sys
import argparse
import csv
import datetime
import numpy as np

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


def make_eval_env(env_name: str, seed: int):
    """
    IMPORTANTE: aqui garantimos que environments com reward shaping
    são avaliados num env com reward original.
    """
    if env_name == "original":
        return make_vec_breakout_env(n_envs=1, seed=seed, render_mode=None)

    elif env_name == "reward":
        # Modelo treinado com shaping, mas avaliado em env base
        return make_vec_breakout_env(n_envs=1, seed=seed, render_mode=None)

    elif env_name == "noise":
        return make_vec_breakout_env_noisy(n_envs=1, seed=seed, render_mode=None)

    elif env_name == "reward_noise":
        # Modelo treinado com reward_noise, mas avaliado em env noisy sem shaping extra
        return make_vec_breakout_env_noisy(n_envs=1, seed=seed, render_mode=None)

    else:
        raise ValueError(f"Unknown env: {env_name}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate PPO model on Breakout env")
    parser.add_argument(
        "--env",
        type=str,
        choices=["original", "reward", "noise", "reward_noise"],
        required=True,
        help="Which environment to evaluate",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=200,
        help="Number of evaluation episodes",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=30000,
        help="Max steps per episode (safety cutoff)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=789,
        help="Eval seed",
    )
    return parser.parse_args()


def save_results(
    experiment_name: str,
    env_name: str,
    model_path: str,
    rewards: np.ndarray,
    episodes: int,
):
    """
    Guarda:
      - ficheiro por episódio: analysis/{experiment_name}_episodes.csv
      - linha de resumo em analysis/eval_summary.csv
    """
    analysis_dir = os.path.join(ROOT_DIR, "analysis")
    os.makedirs(analysis_dir, exist_ok=True)

    timestamp = datetime.datetime.now().isoformat(timespec="seconds")

    # 1) Ficheiro com rewards por episódio
    episodes_path = os.path.join(
        analysis_dir, f"{experiment_name}_episodes.csv"
    )

    with open(episodes_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reward"])
        for i, r in enumerate(rewards, start=1):
            writer.writerow([i, float(r)])

    # 2) Ficheiro de resumo (append)
    summary_path = os.path.join(analysis_dir, "eval_summary.csv")
    header = [
        "timestamp",
        "env_name",
        "experiment_name",
        "model_path",
        "episodes",
        "mean_reward",
        "std_reward",
        "min_reward",
        "max_reward",
    ]

    file_exists = os.path.exists(summary_path)

    with open(summary_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(header)
        writer.writerow(
            [
                timestamp,
                env_name,
                experiment_name,
                os.path.basename(model_path),
                episodes,
                float(rewards.mean()),
                float(rewards.std()),
                float(rewards.min()),
                float(rewards.max()),
            ]
        )

    print(f"\nSaved per-episode rewards to: {episodes_path}")
    print(f"Appended summary row to:      {summary_path}")


def main():
    args = parse_args()
    experiment_name = get_experiment_name(args.env)

    model_dir = os.path.join(ROOT_DIR, "models", experiment_name)

    candidate_names = [
        f"{experiment_name}_10M.zip",
    ]

    model_path = None
    for name in candidate_names:
        p = os.path.join(model_dir, name)
        if os.path.exists(p):
            model_path = p
            break

    if model_path is None:
        raise FileNotFoundError(f"No model found in {model_dir}")

    print(f"Env:         {args.env}")
    print(f"Experiment:  {experiment_name}")
    print(f"Model path:  {model_path}")
    print(f"Episodes:    {args.episodes}")
    print(f"Max steps/ep:{args.max_steps}")

    env = make_eval_env(args.env, seed=args.seed)
    model = PPO.load(model_path)

    rewards = []

    for ep in range(args.episodes):
        obs = env.reset()
        done = False
        ep_reward = 0.0
        steps = 0

        while not done and steps < args.max_steps:
            action, _states = model.predict(obs, deterministic=True)
            obs, r, dones, infos = env.step(action)
            ep_reward += float(r[0])
            done = bool(dones[0])
            steps += 1

        if steps >= args.max_steps:
            print(
                f"Episode {ep + 1}: TRUNCATED at {steps} steps, "
                f"reward = {ep_reward:.2f}"
            )
        else:
            print(
                f"Episode {ep + 1}: finished in {steps} steps, "
                f"reward = {ep_reward:.2f}"
            )

        rewards.append(ep_reward)

    env.close()

    rewards = np.array(rewards, dtype=np.float32)
    print("\n=== Evaluation summary ===")
    print(f"Episodes:        {args.episodes}")
    print(f"Mean reward:     {rewards.mean():.2f}")
    print(f"Std reward:      {rewards.std():.2f}")
    print(f"Min / Max:       [{rewards.min():.2f}, {rewards.max():.2f}]")

    # Guardar resultados em ficheiros
    save_results(
        experiment_name=experiment_name,
        env_name=args.env,
        model_path=model_path,
        rewards=rewards,
        episodes=args.episodes,
    )


if __name__ == "__main__":
    main()