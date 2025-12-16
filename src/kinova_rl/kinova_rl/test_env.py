#!/usr/bin/env python3
"""Test MuJoCo environment loading and basic functionality."""

import numpy as np
from .mujoco_env import KinovaBallCatchMuJoCoEnv


def test_env():
    """Test environment creation and basic operations."""
    print("Testing MuJoCo environment...")
    
    try:
        # Create environment
        env = KinovaBallCatchMuJoCoEnv(
            stage="tracking",
            max_episode_steps=100,
            render_mode=None,
        )
        print("✓ Environment created successfully")
        
        # Test reset
        obs, info = env.reset(seed=42)
        print(f"✓ Reset successful. Observation shape: {obs.shape}")
        print(f"  Observation space: {env.observation_space}")
        print(f"  Action space: {env.action_space}")
        
        # Test step
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)
        print(f"✓ Step successful. Reward: {reward:.4f}, Done: {done}")
        print(f"  Distance: {info['distance']:.4f}m")
        print(f"  Ball pos: {info['ball_pos']}")
        print(f"  EEF pos: {info['eef_pos']}")
        
        # Test a few more steps
        for i in range(5):
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            if done:
                print(f"  Episode ended at step {i+2}")
                break
        
        print("✓ Environment test passed!")
        env.close()
        return True
        
    except Exception as e:
        print(f"✗ Environment test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_env()
    exit(0 if success else 1)

