#!/usr/bin/env python3
"""
Render trained RL model using matplotlib for visualization.
"""

import argparse
import numpy as np
import mujoco
from pathlib import Path
from stable_baselines3 import PPO
from .mujoco_env import KinovaBallCatchMuJoCoEnv
import matplotlib.pyplot as plt
import matplotlib.animation as animation


def render_model(model_path: str, stage: str = "tracking", n_episodes: int = 3):
    """Render trained model with matplotlib animation."""
    
    print(f"Loading model from {model_path}...")
    env = KinovaBallCatchMuJoCoEnv(
        stage=stage,
        max_episode_steps=500,
        render_mode=None,
    )
    
    # Load model
    model = PPO.load(model_path, env=env)
    print("Model loaded successfully!")
    
    # Create renderer
    renderer = mujoco.Renderer(env.model, height=480, width=640)
    
    # Test episodes
    success_count = 0
    total_distance = []
    
    for episode in range(n_episodes):
        print(f"\n=== Episode {episode + 1}/{n_episodes} ===")
        obs, info = env.reset(seed=episode * 100)
        
        episode_reward = 0
        episode_distance = []
        step_count = 0
        
        # Create figure for this episode
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.set_title(f"Episode {episode + 1} - Ball Tracking", fontsize=14, fontweight='bold')
        ax.axis('off')
        
        # Initialize image - 공 초기 위치 확인
        mujoco.mj_forward(env.model, env.data)
        
        # 카메라 설정: 공과 로봇이 모두 보이도록
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(env.model, camera)
        
        # 공과 EEF 위치 확인
        ball_pos = env._get_ball_position()
        eef_pos = env._get_eef_position()
        center_pos = (ball_pos + eef_pos) / 2
        
        # 카메라를 중간 지점을 향하도록 설정
        camera.lookat = center_pos
        camera.distance = np.linalg.norm(ball_pos - eef_pos) * 1.5  # 거리에 맞춰 조정
        camera.azimuth = 45  # 각도 조정
        camera.elevation = -20  # 높이 조정
        
        renderer.update_scene(env.data, camera=camera)
        img = renderer.render()
        im = ax.imshow(img)
        
        frames = []
        done = False
        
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
                
                # 카메라 업데이트: 공과 EEF를 따라가도록
                ball_pos = env._get_ball_position()
                eef_pos = env._get_eef_position()
                center_pos = (ball_pos + eef_pos) / 2
                camera.lookat = center_pos
                camera.distance = max(np.linalg.norm(ball_pos - eef_pos) * 1.5, 1.0)  # 최소 거리 보장
                
                # 공 속도 확인 (디버깅용)
                ball_qvel_start = 7
                ball_vel = env.data.qvel[ball_qvel_start:ball_qvel_start+3]
                
                renderer.update_scene(env.data, camera=camera)
                img = renderer.render()
                im.set_array(img)
                
                # Update title with distance and ball info
                current_dist = info['distance']
                ax.set_title(
                    f"Episode {episode + 1} - Ball: x={ball_pos[0]:.3f}, vx={ball_vel[0]:.2f} | Distance: {current_dist:.4f}m | Step: {step_count}",
                    fontsize=11
                )
            
            return [im]
        
        # Create animation
        anim = animation.FuncAnimation(
            fig, animate, interval=16, blit=True, 
            repeat=False, cache_frame_data=False
        )
        
        print("Showing visualization... Close the window to continue to next episode.")
        plt.show(block=True)
        
        # Episode statistics
        min_distance = min(episode_distance) if episode_distance else float('inf')
        avg_distance = np.mean(episode_distance) if episode_distance else 0
        
        print(f"  Steps: {step_count}")
        print(f"  Total reward: {episode_reward:.2f}")
        print(f"  Min distance: {min_distance:.4f} m")
        print(f"  Avg distance: {avg_distance:.4f} m")
        
        # Check success
        if stage == "catching":
            success = min_distance < env.catch_threshold
        else:
            success = min_distance < 0.1
        
        if success:
            success_count += 1
            print(f"  ✓ Success!")
        else:
            print(f"  ✗ Failed")
        
        total_distance.append(min_distance)
        plt.close(fig)
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Episodes: {n_episodes}")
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
    parser.add_argument("--n_episodes", type=int, default=3,
                       help="Number of episodes to render")
    
    args = parser.parse_args()
    
    render_model(
        model_path=args.model,
        stage=args.stage,
        n_episodes=args.n_episodes,
    )


if __name__ == "__main__":
    main()

