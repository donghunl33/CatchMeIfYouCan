#!/usr/bin/env python3
"""
Interactive visualization of trained RL model using MuJoCo viewer.
This script launches the MuJoCo viewer and runs the trained model.
"""

import argparse
import numpy as np
import mujoco
from pathlib import Path
from stable_baselines3 import PPO
from .mujoco_env import KinovaBallCatchMuJoCoEnv
import time


def visualize_model(model_path: str, stage: str = "tracking", n_episodes: int = 3):
    """Visualize trained model with MuJoCo viewer."""
    
    print(f"Loading model from {model_path}...")
    env = KinovaBallCatchMuJoCoEnv(
        stage=stage,
        max_episode_steps=500,
        render_mode=None,  # We'll handle rendering manually
    )
    
    # Load model
    model = PPO.load(model_path, env=env)
    print("Model loaded successfully!")
    
    # Launch MuJoCo viewer
    print("\n" + "=" * 60)
    print("Launching MuJoCo viewer...")
    print("The viewer will show the robot tracking the ball.")
    print("Close the viewer window to exit.")
    print("=" * 60 + "\n")
    
    # Use Renderer for visualization
    renderer = mujoco.Renderer(env.model, height=480, width=640)
    
    try:
        import matplotlib.pyplot as plt
        import matplotlib.animation as animation
        
        # Create figure for animation
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.set_title("RL Model Visualization - Ball Tracking")
        ax.axis('off')
        im = ax.imshow(np.zeros((480, 640, 3), dtype=np.uint8))
        
        def animate(frame):
            nonlocal obs, done, episode_reward, episode_distance, step_count
            
            if not done:
                # Get action from model
                action, _ = model.predict(obs, deterministic=True)
                
                # Step environment
                obs, reward, done, truncated, info = env.step(action)
                
                episode_reward += reward
                episode_distance.append(info['distance'])
                step_count += 1
                
                # Render
                mujoco.mj_forward(env.model, env.data)
                renderer.update_scene(env.data)
                img = renderer.render()
                im.set_array(img)
            
            return [im]
        
        for episode in range(n_episodes):
            print(f"\n=== Episode {episode + 1}/{n_episodes} ===")
            obs, info = env.reset(seed=episode * 100)
            
            episode_reward = 0
            episode_distance = []
            step_count = 0
            done = False
            
            # Create animation
            anim = animation.FuncAnimation(fig, animate, interval=16, blit=True, repeat=False)
            plt.show(block=True)
            
            # Episode statistics
            min_distance = min(episode_distance) if episode_distance else float('inf')
            avg_distance = np.mean(episode_distance) if episode_distance else 0
            
            print(f"  Steps: {step_count}")
            print(f"  Total reward: {episode_reward:.2f}")
            print(f"  Min distance: {min_distance:.4f} m")
            print(f"  Avg distance: {avg_distance:.4f} m")
            
    except ImportError:
        print("Error: matplotlib not available for visualization.")
        print("Running without visualization...")
        # Fallback: just run the episodes
        for episode in range(n_episodes):
            print(f"\n=== Episode {episode + 1}/{n_episodes} ===")
            obs, info = env.reset(seed=episode * 100)
            
            episode_reward = 0
            episode_distance = []
            step_count = 0
            
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, truncated, info = env.step(action)
                
                episode_reward += reward
                episode_distance.append(info['distance'])
                step_count += 1
                
                mujoco.mj_forward(env.model, env.data)
                time.sleep(0.016)
            
            min_distance = min(episode_distance) if episode_distance else float('inf')
            avg_distance = np.mean(episode_distance) if episode_distance else 0
            
            print(f"  Steps: {step_count}")
            print(f"  Total reward: {episode_reward:.2f}")
            print(f"  Min distance: {min_distance:.4f} m")
            print(f"  Avg distance: {avg_distance:.4f} m")
    
    env.close()


def main():
    parser = argparse.ArgumentParser(description="Visualize trained RL model")
    parser.add_argument("--model", type=str, required=True,
                       help="Path to trained model")
    parser.add_argument("--stage", type=str, default="tracking", choices=["tracking", "catching"],
                       help="Stage: tracking or catching")
    parser.add_argument("--n_episodes", type=int, default=3,
                       help="Number of episodes to visualize")
    
    args = parser.parse_args()
    
    visualize_model(
        model_path=args.model,
        stage=args.stage,
        n_episodes=args.n_episodes,
    )


if __name__ == "__main__":
    main()

