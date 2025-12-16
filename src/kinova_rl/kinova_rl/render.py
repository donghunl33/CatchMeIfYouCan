#!/usr/bin/env python3
"""
Render trained model for video creation.
"""

import argparse
import numpy as np
from pathlib import Path
from stable_baselines3 import PPO
from .mujoco_env import KinovaBallCatchMuJoCoEnv
import mujoco.viewer


def render_model(model_path: str, stage: str = "tracking", n_episodes: int = 10, save_video: bool = False):
    """Render trained model episodes."""
    
    print(f"Loading model from {model_path}...")
    env = KinovaBallCatchMuJoCoEnv(
        stage=stage,
        max_episode_steps=500,
        render_mode="human",
    )
    
    # Load model
    model = PPO.load(model_path, env=env)
    print("Model loaded successfully!")
    
    # Statistics
    success_count = 0
    total_distance = []
    
    for episode in range(n_episodes):
        print(f"\nEpisode {episode + 1}/{n_episodes}")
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
            
            # Render
            env.render()
        
        # Episode statistics
        min_distance = min(episode_distance) if episode_distance else float('inf')
        avg_distance = np.mean(episode_distance) if episode_distance else 0
        
        print(f"  Steps: {step_count}, Reward: {episode_reward:.2f}")
        print(f"  Min distance: {min_distance:.4f} m, Avg distance: {avg_distance:.4f} m")
        
        # Check success
        if stage == "catching":
            success = min_distance < env.catch_threshold
        else:
            success = min_distance < 0.1
        
        if success:
            success_count += 1
            print(f"  ✓ Success!")
        
        total_distance.append(min_distance)
    
    # Summary
    print("\n" + "=" * 60)
    print(f"Success rate: {success_count}/{n_episodes} ({100*success_count/n_episodes:.1f}%)")
    print(f"Average min distance: {np.mean(total_distance):.4f} m")
    print(f"Best min distance: {np.min(total_distance):.4f} m")
    
    env.close()


def main():
    parser = argparse.ArgumentParser(description="Render trained RL model")
    parser.add_argument("--model", type=str, required=True,
                       help="Path to trained model")
    parser.add_argument("--stage", type=str, default="tracking", choices=["tracking", "catching"],
                       help="Stage: tracking or catching")
    parser.add_argument("--n_episodes", type=int, default=10,
                       help="Number of episodes to render")
    
    args = parser.parse_args()
    
    render_model(
        model_path=args.model,
        stage=args.stage,
        n_episodes=args.n_episodes,
    )


if __name__ == "__main__":
    main()

