#!/usr/bin/env python3
"""
Test and visualize trained RL model.
"""

import argparse
import numpy as np
from pathlib import Path
from stable_baselines3 import PPO
from .mujoco_env import KinovaBallCatchMuJoCoEnv
import mujoco
import time
import subprocess
import sys


def test_model(model_path: str, stage: str = "tracking", n_episodes: int = 5, render: bool = True):
    """Test trained model and visualize."""
    
    print(f"Loading model from {model_path}...")
    env = KinovaBallCatchMuJoCoEnv(
        stage=stage,
        max_episode_steps=500,
        render_mode="human" if render else None,
    )
    
    # Load model
    model = PPO.load(model_path, env=env)
    print("Model loaded successfully!")
    
    # For rendering, we'll use a simple approach: print status and let user visualize manually
    # Or use mujoco.viewer via command line
    if render:
        print("=" * 60)
        print("RENDERING MODE")
        print("=" * 60)
        print("Note: MuJoCo viewer will show the simulation in real-time.")
        print("The robot will track the ball using the trained model.")
        print("=" * 60)
    
    # Test episodes
    success_count = 0
    total_distance = []
    episode_lengths = []
    
    for episode in range(n_episodes):
        print(f"\n=== Episode {episode + 1}/{n_episodes} ===")
        obs, info = env.reset(seed=episode * 100)
        
        episode_reward = 0
        episode_distance = []
        step_count = 0
        
        done = False
        while not done:
            # Get action from model
            action, _ = model.predict(obs, deterministic=True)
            
            # Step environment
            obs, reward, done, truncated, info = env.step(action)
            
            episode_reward += reward
            episode_distance.append(info['distance'])
            step_count += 1
            
            if render:
                # Forward simulation for rendering
                mujoco.mj_forward(env.model, env.data)
                # Small delay for smooth visualization
                time.sleep(0.016)  # ~60 FPS
        
        # Episode statistics
        min_distance = min(episode_distance) if episode_distance else float('inf')
        avg_distance = np.mean(episode_distance) if episode_distance else 0
        
        print(f"  Steps: {step_count}")
        print(f"  Total reward: {episode_reward:.2f}")
        print(f"  Min distance: {min_distance:.4f} m")
        print(f"  Avg distance: {avg_distance:.4f} m")
        
        # Check success (for catching stage: distance < threshold, for tracking: min distance < 0.1m)
        if stage == "catching":
            success = min_distance < env.catch_threshold
        else:
            success = min_distance < 0.1  # 10cm for tracking
        
        if success:
            success_count += 1
            print(f"  ✓ Success!")
        else:
            print(f"  ✗ Failed")
        
        total_distance.append(min_distance)
        episode_lengths.append(step_count)
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Episodes: {n_episodes}")
    print(f"Success rate: {success_count}/{n_episodes} ({100*success_count/n_episodes:.1f}%)")
    print(f"Average min distance: {np.mean(total_distance):.4f} m")
    print(f"Best min distance: {np.min(total_distance):.4f} m")
    print(f"Average episode length: {np.mean(episode_lengths):.1f} steps")
    
    env.close()


def main():
    parser = argparse.ArgumentParser(description="Test trained RL model")
    parser.add_argument("--model", type=str, required=True,
                       help="Path to trained model")
    parser.add_argument("--stage", type=str, default="tracking", choices=["tracking", "catching"],
                       help="Stage: tracking or catching")
    parser.add_argument("--n_episodes", type=int, default=5,
                       help="Number of test episodes")
    parser.add_argument("--no-render", action="store_true",
                       help="Disable rendering")
    
    args = parser.parse_args()
    
    test_model(
        model_path=args.model,
        stage=args.stage,
        n_episodes=args.n_episodes,
        render=not args.no_render,
    )


if __name__ == "__main__":
    main()

