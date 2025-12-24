import os
import sys
import argparse

                                        ######## tensorboard --logdir logs #########
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from stable_baselines3 import PPO, DQN, A2C
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.logger import HParam


from envs.breakout_base import make_vec_breakout_env
from envs.breakout_reward_shaped import make_vec_breakout_env_reward
from envs.breakout_noisy import make_vec_breakout_env_noisy
from envs.breakout_reward_noisy import make_vec_breakout_env_reward_noisy


DEFAULT_ENV = "reward"
DEFAULT_ALGO = "dqn"
DEFAULT_N_ENVS = 8
DEFAULT_SEED = 0
DEFAULT_TIMESTEPS = 1_000_000

def parse_args():
    parser = argparse.ArgumentParser(description="Universal Breakout PPO training")

    parser.add_argument(
        "--env",
        type=str,
        choices=["original", "reward", "noise", "reward_noise"],
        default=DEFAULT_ENV,
        required=True,
        help="Which environment to train",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_TIMESTEPS,
        help="Number of training timesteps",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed",
    )

    parser.add_argument(
        "--n_envs",
        type=int,
        default=DEFAULT_N_ENVS,
        help="Number of parallel envs",
    )

    parser.add_argument(
        "--algo",
        type=str,
        choices=["ppo", "dqn", "a2c"],
        default=DEFAULT_ALGO,
        help="Which RL algorithm to use",
    )

    return parser.parse_args()


def get_env_factories(algo, env_name, n_envs, seed):
    """
    Devolve:
      - experiment_name (nome da pasta em models/logs)
      - função que cria env de treino
      - função que cria env de eval (SEM reward shaping para comparações justas)
    """

    if env_name == "original":
        experiment = f"{algo}_breakout_original"

        train_env_fn = lambda: make_vec_breakout_env(
            n_envs=n_envs, seed=seed, render_mode=None
        )

        eval_env_fn = lambda: make_vec_breakout_env(
            n_envs=1, seed=seed + 10_000, render_mode=None
        )

    elif env_name == "reward":
        experiment = f"{algo}_breakout_reward_shaped"

        # TREINO com reward shaping
        train_env_fn = lambda: make_vec_breakout_env_reward(
            n_envs=n_envs, seed=seed, render_mode=None
        )

        # EVAL em env base (reward "puro" do jogo)
        eval_env_fn = lambda: make_vec_breakout_env(
            n_envs=1, seed=seed + 10_000, render_mode=None
        )

    elif env_name == "noise":
        experiment = f"{algo}_breakout_noisy"

        train_env_fn = lambda: make_vec_breakout_env_noisy(
            n_envs=n_envs, seed=seed, render_mode=None
        )

        eval_env_fn = lambda: make_vec_breakout_env_noisy(
            n_envs=1, seed=seed + 10_000, render_mode=None
        )

    elif env_name == "reward_noise":
        experiment = f"{algo}_breakout_reward_noisy"

        # TREINO com reward shaping + noise
        train_env_fn = lambda: make_vec_breakout_env_reward_noisy(
            n_envs=n_envs, seed=seed, render_mode=None
        )

        # EVAL em env noisy SEM shaping
        eval_env_fn = lambda: make_vec_breakout_env_noisy(
            n_envs=1, seed=seed + 10_000, render_mode=None
        )

    else:
        raise ValueError(f"Unknown env: {env_name}")

    return experiment, train_env_fn, eval_env_fn

def make_model(algo, lr, gamma, bufferSize, env, seed, log_dir):
    if algo == "ppo":
        model = PPO(
            "CnnPolicy",
            env,
            learning_rate=2.5e-4,
            n_steps=128,
            batch_size=256,
            gamma=0.99,
            gae_lambda=0.95,
            n_epochs=4,
            clip_range=0.1,
            ent_coef=0.01,
            vf_coef=0.5,
            max_grad_norm=0.5,
            tensorboard_log=log_dir,
            seed=seed,
            verbose=1,
            device="auto",
        )
    elif algo == "dqn":
        model = DQN(
            policy="CnnPolicy",
            env=env,        
            learning_rate=lr,
            buffer_size=bufferSize,
            learning_starts=50000, 
            batch_size=64,
            tau=1.0,
            gamma=gamma,
            train_freq=4,
            gradient_steps=1,
            replay_buffer_class=None,
            replay_buffer_kwargs=None,
            optimize_memory_usage=False,
            target_update_interval=10000,
            exploration_fraction=0.5,
            exploration_initial_eps=1.0,
            exploration_final_eps=0.05,
            max_grad_norm=10,
            tensorboard_log=log_dir,
            policy_kwargs=None,
            verbose=1,
            seed=seed,
            device="auto",
            _init_setup_model=True
        )

    elif algo == "a2c":
        model = A2C(
            "CnnPolicy",                # Usando CnnPolicy para o modelo
            env,                        # Ambiente
            learning_rate=7e-4,         # A taxa de aprendizado (RMSProp, conforme A3C)
            n_steps=5,                  # Tamanho do passo para o rollout (n_steps ajustado para um valor mais alto)
            gamma=0.99,                 # Fator de desconto
            gae_lambda=0.95,            # Generalized Advantage Estimation
            ent_coef=0.01,              # Coeficiente da entropia (ajuda a explorar mais)
            vf_coef=0.5,                # Coeficiente da perda do valor (valor da função de valor)
            max_grad_norm=40.0,         # Clipping de gradiente (A3C usa 40)
            alpha=0.99,                 # Decaimento do RMSProp
            epsilon=1e-5,               # Epsilon para o RMSProp (pequeno valor para estabilizar a atualização)
            tensorboard_log=log_dir,    # Diretório do log do TensorBoard
            lr_schedule="linear",        # Programação da taxa de aprendizado (diminui linearmente)
            seed=seed,                  # Semente aleatória para reprodutibilidade
            verbose=1,                  # Verbosidade para log
            device="auto",              # Usar dispositivo automático (CPU ou GPU)
        )
    else:
        raise ValueError(f"Unknown algorithm: {algo}")

    return model

def main(lr=1e-4, gamma=0.99, bufferSize=100000):
    args = parse_args()

    experiment_name, train_env_fn, eval_env_fn = get_env_factories(
        args.algo, args.env, args.n_envs, args.seed
    )

    log_dir = os.path.join(ROOT_DIR, "logs", experiment_name)
    model_dir = os.path.join(ROOT_DIR, "models", experiment_name)
    eval_log_dir = os.path.join(ROOT_DIR, "logs", f"{experiment_name}_eval")

    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(eval_log_dir, exist_ok=True)

    env = train_env_fn()

    model = make_model(args.algo, lr, gamma, bufferSize, env, args.seed, log_dir)

    eval_env = eval_env_fn()
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=model_dir,
        log_path=eval_log_dir,
        eval_freq=25_000 // args.n_envs,
        n_eval_episodes=10,
        deterministic=True,
        render=False,
    )

    print(f"Training env: {args.env}")
    print(f"Experiment:   {experiment_name}")
    print(f"Timesteps:    {args.steps}")
    print(f"n_envs:       {args.n_envs}")
    print(f"seed:         {args.seed}")

    model.learn(
        total_timesteps=args.steps,
        callback=[eval_callback],
        progress_bar=True,
        tb_log_name=f"{args.algo.upper()}_lr{lr}_gamma{gamma}_bufferSize{bufferSize}_explorationFraction{0.5}_maxGradNorm{10}"
    )

    final_path = os.path.join(model_dir, f"{experiment_name}_lr{lr}_gamma{gamma}_bufferSize{bufferSize}_explorationFraction{0.5}_maxGradNorm{10}.zip")
    model.save(final_path)
    print(f"\nTraining complete. Saved final model to {final_path}.zip")

    env.close()
    eval_env.close()
    print("Envs closed. Done.")


if __name__ == "__main__":
    gabriel = [
        {"lr": 1e-5, "gamma": 0.90, "bufferSize": 30000},
        {"lr": 1e-5, "gamma": 0.90, "bufferSize": 60000},
        {"lr": 1e-5, "gamma": 0.90, "bufferSize": 90000},
        {"lr": 1e-5, "gamma": 0.99, "bufferSize": 30000},
        {"lr": 1e-5, "gamma": 0.99, "bufferSize": 60000},
        {"lr": 1e-5, "gamma": 0.99, "bufferSize": 90000},
        {"lr": 5e-5, "gamma": 0.90, "bufferSize": 30000},
        {"lr": 5e-5, "gamma": 0.90, "bufferSize": 60000}
    ]
    andre = [
        # {"lr": 5e-5, "gamma": 0.90, "bufferSize": 90000},
        # {"lr": 5e-5, "gamma": 0.99, "bufferSize": 30000},
        # {"lr": 5e-5, "gamma": 0.99, "bufferSize": 60000},
        # {"lr": 5e-5, "gamma": 0.99, "bufferSize": 90000},
        {"lr": 1e-4, "gamma": 0.90, "bufferSize": 30000},
        # {"lr": 1e-4, "gamma": 0.90, "bufferSize": 60000},
        # {"lr": 1e-4, "gamma": 0.90, "bufferSize": 90000},
        # {"lr": 1e-4, "gamma": 0.99, "bufferSize": 30000}
    ]
    ze = [
        {"lr": 1e-4, "gamma": 0.99, "bufferSize": 60000},
        {"lr": 1e-4, "gamma": 0.99, "bufferSize": 90000},
        {"lr": 5e-4, "gamma": 0.90, "bufferSize": 30000},
        {"lr": 5e-4, "gamma": 0.90, "bufferSize": 60000},
        {"lr": 5e-4, "gamma": 0.90, "bufferSize": 90000},
        {"lr": 5e-4, "gamma": 0.99, "bufferSize": 30000},
        {"lr": 5e-4, "gamma": 0.99, "bufferSize": 60000},
        {"lr": 5e-4, "gamma": 0.99, "bufferSize": 90000}
    ]

    who_am_i = andre #MUDA AQUI PARA O TEU NOME

    for combination in who_am_i:
        main(lr=combination["lr"], gamma=combination["gamma"], bufferSize=combination["bufferSize"])