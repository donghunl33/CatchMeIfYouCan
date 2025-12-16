#!/usr/bin/env python3
"""
Training script for Kinova ball catching using Stable-Baselines3.
"""

import argparse
import os
from pathlib import Path
from typing import Optional

from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from .mujoco_env import KinovaBallCatchMuJoCoEnv


def make_env(stage: str, rank: int = 0, seed: int = 0):
    """Create and wrap environment."""
    # MuJoCo simulation environment
    env = KinovaBallCatchMuJoCoEnv(
        render_mode=None,  # Set to "human" for visualization
        max_episode_steps=500,
        stage=stage,  # "tracking" or "catching"
    )
    
    env = Monitor(env, filename=None, allow_early_resets=True)
    env.reset(seed=seed + rank)
    return env


def main():
    parser = argparse.ArgumentParser(description="Train RL agent for Kinova ball catching")
    parser.add_argument("--stage", type=str, default="tracking", choices=["tracking", "catching"],
                       help="Training stage: 'tracking' (Stage 1) or 'catching' (Stage 2)")
    parser.add_argument("--load_from", type=str, default=None,
                       help="Path to Stage 1 model to load for Stage 2 fine-tuning")
    parser.add_argument("--algorithm", type=str, default="PPO", choices=["PPO", "SAC", "TD3"],
                       help="RL algorithm to use")
    parser.add_argument("--total_timesteps", type=int, default=1_000_000,
                       help="Total training timesteps")
    parser.add_argument("--log_dir", type=str, default="./logs",
                       help="Directory for logs and checkpoints")
    parser.add_argument("--save_freq", type=int, default=50_000,
                       help="Frequency of saving checkpoints")
    parser.add_argument("--eval_freq", type=int, default=25_000,
                       help="Frequency of evaluation")
    parser.add_argument("--n_envs", type=int, default=4,
                       help="Number of parallel environments")
    parser.add_argument("--seed", type=int, default=0,
                       help="Random seed for reproducibility")
    
    args = parser.parse_args()
    
    # Validate stage and load_from
    if args.stage == "catching" and args.load_from is None:
        print("Warning: Stage 2 (catching) should load weights from Stage 1. Use --load_from to specify model path.")
    
    # Create environment(s)
    if args.n_envs == 1:
        env = DummyVecEnv([lambda: make_env(args.stage, rank=0, seed=args.seed)])
    else:
        env = SubprocVecEnv([
            lambda rank=i: make_env(args.stage, rank=rank, seed=args.seed + rank * 1000)
            for i in range(args.n_envs)
        ])
    
    # Create model
    log_dir = Path(args.log_dir) / args.stage
    log_dir.mkdir(parents=True, exist_ok=True)
    
    model_class = {"PPO": PPO, "SAC": SAC, "TD3": TD3}[args.algorithm]
    
    # Load model if specified (for Stage 2)
    if args.load_from is not None:
        print(f"Loading model from {args.load_from}...")
        model = model_class.load(args.load_from, env=env)
        print("Model loaded successfully!")
    else:
        # Create new model
        model = model_class(
            "MlpPolicy",
            env,
            verbose=1,
            tensorboard_log=str(log_dir / "tensorboard"),
            device="auto",
        )
    
    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=args.save_freq,
        save_path=str(log_dir / "checkpoints"),
        name_prefix=f"kinova_rl_{args.stage}",
    )
    
    # Evaluation environment
    eval_env = DummyVecEnv([lambda: make_env(args.stage, rank=0, seed=9999)])
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(log_dir / "best_model"),
        log_path=str(log_dir / "evaluations"),
        eval_freq=args.eval_freq,
        deterministic=True,
        render=False,
    )
    
    # Train
    print(f"Starting {args.stage} training with {args.algorithm} for {args.total_timesteps} steps...")
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=[checkpoint_callback, eval_callback],
        progress_bar=True,
    )
    
    # Save final model
    final_model_path = log_dir / "final_model"
    model.save(str(final_model_path))
    print(f"Training complete! Model saved to {final_model_path}")
    
    # Cleanup
    env.close()


if __name__ == "__main__":
    main()

