# Reinforcement Learning on Atari Breakout

A comprehensive reinforcement learning framework for training and evaluating algorithms on customized Atari Breakout environments. This project implements PPO, DQN, and A2C algorithms with environment modifications including reward shaping, observation noise, and combined variants, providing systematic analysis of RL algorithm performance under different conditions.

## Overview

This project explores how reinforcement learning algorithms perform on modified Atari Breakout environments, investigating the impact of reward shaping, observation noise, and their combinations. Using Stable-Baselines3 and Gymnasium, it provides a unified training framework with comprehensive evaluation, logging, and analysis tools.

## Key Features

### Multiple RL Algorithms
- **PPO (Proximal Policy Optimization)**: On-policy actor-critic method
- **DQN (Deep Q-Network)**: Off-policy value-based method
- **A2C (Advantage Actor-Critic)**: Synchronous on-policy method

### Environment Variants
- **Original Breakout**: Standard Atari Breakout with sparse rewards
- **Reward-Shaped**: Enhanced reward structure with life penalties and combo bonuses
- **Noisy Observations**: Stochastic action repeats and visual noise
- **Combined**: Reward shaping + observation noise

### Advanced Analysis
- **Hyperparameter Optimization**: Systematic parameter sweeps
- **Environment Comparison**: Performance analysis across variants
- **Evaluation Metrics**: Comprehensive scoring and statistical analysis
- **Visualization**: Training curves, evaluation results, and comparative plots

## Project Structure

```
10.Reinforcement_Learning_Gymnasium/
├── Core Framework/
│   ├── train.py                          # Unified training script
│   ├── PLANO.txt                         # Project planning and customization ideas
│   └── README.md                         # This file
│
├── Environment Variants/
│   ├── envs/
│   │   ├── __init__.py
│   │   ├── breakout_base.py              # Original Breakout environment
│   │   ├── breakout_reward_shaped.py     # Reward shaping modifications
│   │   ├── breakout_noisy.py             # Observation noise additions
│   │   └── breakout_reward_noisy.py      # Combined modifications
│   └── requirements.txt                  # Python dependencies
│
├── Analysis Notebooks/
│   ├── 1.PPOEnvsBehaviour.ipynb          # PPO environment comparison
│   ├── 2.Comparison.ipynb                # Algorithm and environment comparison
│   └── 3.HyperparametersAnalysis.ipynb   # Hyperparameter optimization
│
├── Training Outputs/
│   ├── models/                           # Saved model checkpoints
│   │   ├── ppo_breakout_original/        # PPO models by environment
│   │   ├── dqn_breakout_reward_shaped/   # DQN models by environment
│   │   └── a2c_breakout_reward_shaped/   # A2C models by environment
│   │
│   ├── logs/                             # TensorBoard logs
│   │   ├── ppo_breakout_original/        # Training logs by experiment
│   │   ├── dqn_breakout_reward_shaped/
│   │   └── *_eval/                       # Evaluation logs
│   │
│   └── videos/                           # Training demonstration videos
│
├── Evaluation Results/
│   └── analysis/
│       ├── eval_summary.csv              # Aggregated evaluation results
│       ├── ppo_breakout_*.csv            # Algorithm-specific episode data
│       └── (other evaluation metrics)
│
└── Documentation/
    ├── READ.me                           # Original project documentation
    └── Refferences.txt                   # Research paper references
```

## Environment Modifications

### Reward Shaping (breakout_reward_shaped.py)
**Motivation**: Original Breakout has sparse rewards (only brick hits). Reward shaping provides denser learning signals.

**Modifications**:
- **Life Loss Penalty**: -2.0 points per life lost
- **Step Penalty**: -0.001 points per timestep (encourages efficiency)
- **Combo Bonus**: +0.05 × consecutive brick hits
- **Top Combo Bonus**: +0.5 when combo ≥ 8 bricks

**Expected Effects**:
- Faster initial learning
- More stable paddle control
- Reduced reckless behavior
- Better long-term performance

### Observation Noise (breakout_noisy.py)
**Motivation**: Real-world RL deals with sensor uncertainty and action execution failures.

**Modifications**:
- **Sticky Actions**: 25% chance of repeating previous action
- **Visual Noise**: Gaussian noise added to pixel observations
- **Action Delay**: Occasional action execution delays

**Expected Effects**:
- More robust policies
- Better generalization
- Slower learning curves
- Realistic performance assessment

### Combined Environment (breakout_reward_noisy.py)
**Motivation**: Study interaction effects between reward shaping and observation noise.

**Modifications**: Combines all reward shaping and noise features.

**Research Questions**:
- Does reward shaping help in noisy environments?
- Are noise-robust policies affected by reward structure?
- Optimal hyperparameter settings for combined challenges?

## Training Framework

### Unified Training Script (train.py)
```bash
# Train PPO on reward-shaped environment
python train.py --env reward --algo ppo --steps 1000000

# Train DQN with custom hyperparameters
python train.py --env noise --algo dqn --lr 0.0001 --buffer-size 60000

# Train A2C on combined environment
python train.py --env reward_noise --algo a2c --n-envs 16
```

### Command Line Arguments
- `--env`: Environment variant (original/reward/noise/reward_noise)
- `--algo`: RL algorithm (ppo/dqn/a2c)
- `--steps`: Training timesteps
- `--lr`: Learning rate
- `--seed`: Random seed for reproducibility
- `--n-envs`: Number of parallel environments

### Hyperparameter Optimization
**PPO Parameters**:
- Learning Rate: [2.5e-4, 1e-3, 2.5e-3]
- Clip Range: [0.1, 0.2, 0.3]
- Value Function Coefficient: [0.5, 1.0]

**DQN Parameters**:
- Learning Rate: [1e-3, 1e-4, 1e-5]
- Buffer Size: [30k, 60k, 90k]
- Exploration Fraction: [0.1, 0.5, 0.9]
- Gamma: [0.9, 0.99]

**A2C Parameters**:
- Learning Rate: [7e-4, 1e-3, 2e-3]
- Entropy Coefficient: [0.0, 0.01, 0.1]

## Evaluation and Analysis

### Automated Evaluation
- **EvalCallback**: Periodic evaluation during training
- **Deterministic Policy**: Greedy action selection for evaluation
- **Multiple Episodes**: Statistical significance
- **TensorBoard Logging**: Real-time monitoring

### Performance Metrics
- **Episode Reward**: Total reward per episode
- **Episode Length**: Steps per episode
- **Success Rate**: Games completed successfully
- **Learning Stability**: Reward variance analysis

### Comparative Analysis
- **Algorithm Comparison**: PPO vs DQN vs A2C performance
- **Environment Impact**: How modifications affect learning
- **Hyperparameter Sensitivity**: Parameter importance analysis
- **Statistical Significance**: Confidence intervals and p-values

## Installation and Setup

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended)
- 8GB+ RAM

### Dependencies
```bash
pip install -r requirements.txt
```

Key packages:
- `stable-baselines3[extra]`: RL algorithms and utilities
- `gymnasium[atari,accept-rom-license]`: Atari environments
- `torch`: PyTorch deep learning framework
- `tensorboard`: Training visualization

### Environment Setup
```bash
# Install Atari ROMs
pip install gymnasium[atari,accept-rom-license]

# Verify installation
python -c "import gymnasium; env = gymnasium.make('ALE/Breakout-v5'); print('Setup complete')"
```

### Training Examples

#### Basic Training
```python
from train import train_agent

# Train PPO on reward-shaped environment
train_agent(
    env_name="reward",
    algo_name="ppo",
    total_timesteps=1_000_000,
    seed=42
)
```

#### Custom Environment Training
```python
from stable_baselines3 import PPO
from envs.breakout_reward_shaped import make_vec_breakout_env_reward

# Create environment
env = make_vec_breakout_env_reward(n_envs=8, seed=42)

# Create and train agent
model = PPO("CnnPolicy", env, verbose=1)
model.learn(total_timesteps=500_000)

# Save model
model.save("models/ppo_breakout_reward_custom")
```

#### Evaluation
```python
from stable_baselines3.common.evaluation import evaluate_policy

# Load trained model
model = PPO.load("models/ppo_breakout_reward_custom")

# Evaluate
mean_reward, std_reward = evaluate_policy(
    model, env, n_eval_episodes=10, deterministic=True
)
print(f"Mean reward: {mean_reward:.2f} ± {std_reward:.2f}")
```

## Analysis Notebooks

### 1. PPO Environment Behavior Analysis
- **Comparative Study**: PPO performance across all environment variants
- **Learning Curves**: Training progress visualization
- **Statistical Analysis**: Significance testing between environments
- **Behavioral Insights**: How reward shaping affects agent behavior

### 2. Algorithm Comparison
- **Cross-Algorithm Analysis**: PPO vs DQN vs A2C performance
- **Environment Interactions**: How algorithms respond to modifications
- **Computational Efficiency**: Training time and resource usage
- **Robustness Assessment**: Performance stability analysis

### 3. Hyperparameter Optimization
- **Parameter Sweeps**: Systematic hyperparameter exploration
- **Sensitivity Analysis**: Which parameters matter most
- **Optimization Results**: Best configurations per algorithm/environment
- **Generalization**: Transferability of optimal settings

## Results and Findings

### Key Insights
- **Reward Shaping Benefits**: Denser rewards accelerate learning
- **Noise Robustness**: Algorithms adapt differently to observation uncertainty
- **Algorithm Preferences**: PPO generally most stable, DQN most sample-efficient
- **Hyperparameter Interactions**: Environment modifications change optimal settings

### Performance Benchmarks
- **Original Environment**: Baseline performance metrics
- **Reward-Shaped**: Learning speed and final performance improvements
- **Noisy Environment**: Robustness and generalization capabilities
- **Combined Challenges**: Interaction effects and adaptation strategies

## Research Contributions

### Methodological Advances
- **Unified Framework**: Standardized training and evaluation pipeline
- **Environment Variants**: Systematic difficulty modifications
- **Comprehensive Analysis**: Multi-dimensional performance assessment
- **Reproducibility**: Fixed seeds and detailed configuration logging

### Practical Applications
- **Curriculum Learning**: Progressive difficulty for RL training
- **Robust RL**: Training agents for real-world uncertainty
- **Benchmarking**: Standardized evaluation for RL algorithms
- **Hyperparameter Transfer**: Cross-environment parameter optimization

## Future Work

### Algorithm Extensions
- **SAC/TD3**: Off-policy actor-critic methods
- **Rainbow DQN**: Combined DQN improvements
- **PPO Variants**: Trust region policy optimization extensions
- **Meta-Learning**: Few-shot adaptation to new environments

### Environment Modifications
- **Dynamic Difficulty**: Adaptive challenge levels
- **Multi-Agent Scenarios**: Competitive/cooperative Breakout
- **Partial Observability**: Limited field of view
- **Procedural Generation**: Randomized level creation

### Analysis Enhancements
- **Interpretability**: Understanding agent decision-making
- **Sample Efficiency**: Learning speed comparisons
- **Generalization**: Transfer to other Atari games
- **Real-time Adaptation**: Online learning capabilities

## References

### Key Papers
- **PPO**: Schulman et al. (2017) - Proximal Policy Optimization
- **DQN**: Mnih et al. (2015) - Human-level control through deep RL
- **A2C**: Mnih et al. (2016) - Asynchronous methods for deep RL
- **Reward Shaping**: Ng et al. (1999) - Policy invariance under reward transformations

### Atari RL Research
- **Atari Benchmarks**: Standard evaluation protocols
- **Environment Modifications**: Robustness and generalization studies
- **Hyperparameter Optimization**: Automated algorithm configuration

## Team and Acknowledgments

This project represents a comprehensive study of reinforcement learning algorithm behavior under controlled environmental variations.

## License

Academic research project. Please cite appropriately when using results or code.

## Usage Notes

- **Computational Requirements**: GPU recommended for reasonable training times
- **Reproducibility**: Use provided seeds for consistent results
- **Scalability**: Adjust `n_envs` based on available computational resources
- **Monitoring**: Use TensorBoard for real-time training progress visualization