#!/usr/bin/env python3
"""
Render ball throwing in MuJoCo viewer.
공이 정확히 EEF 위치로 들어오는지 MuJoCo viewer로 확인
"""

import numpy as np
import mujoco
from .mujoco_env import KinovaBallCatchMuJoCoEnv
import time


def render_ball_throw(n_tests=5):
    """MuJoCo viewer로 공 던지기 렌더링"""
    
    env = KinovaBallCatchMuJoCoEnv(stage='tracking', render_mode=None)
    
    # EEF 초기 위치 확인
    obs, info = env.reset(seed=42)
    eef_pos = env._get_eef_position()
    print(f"Initial EEF position: x={eef_pos[0]:.4f}, y={eef_pos[1]:.4f}, z={eef_pos[2]:.4f}")
    
    # 목표 범위: EEF 기준 y ±0.3m, z ±0.3m
    target_y_range = [eef_pos[1] - 0.3, eef_pos[1] + 0.3]
    target_z_range = [max(eef_pos[2] - 0.3, eef_pos[2] - 0.2), eef_pos[2] + 0.3]
    
    print(f"Target range: y=[{target_y_range[0]:.4f}, {target_y_range[1]:.4f}], z=[{target_z_range[0]:.4f}, {target_z_range[1]:.4f}]")
    print("\n" + "="*60)
    
    for test_idx in range(n_tests):
        print(f"\nTest {test_idx + 1}/{n_tests}")
        
        # 목표 위치: EEF 기준 y ±0.3m, z ±0.3m 범위 내 랜덤
        target_y = np.random.uniform(*target_y_range)
        target_z = np.random.uniform(*target_z_range)
        target_pos = np.array([eef_pos[0], target_y, target_z])
        
        print(f"Target: y={target_y:.4f}, z={target_z:.4f}")
        
        # 공 초기 위치: x=2.7m, y=0, z=0.5
        ball_start = np.array([2.7, 0.0, 0.5])
        
        # 물리학적으로 계산된 초기 속도
        gravity = env.model.opt.gravity
        gz = gravity[2]
        
        dx = target_pos[0] - ball_start[0]
        dy = target_pos[1] - ball_start[1]
        dz = target_pos[2] - ball_start[2]
        
        # 비행 시간 제어
        desired_flight_time = np.random.uniform(0.7, 1.1)
        vx = abs(dx) / desired_flight_time
        vx = np.clip(vx, -3.5, -1.8)
        flight_time = abs(dx / vx)
        
        vy = dy / flight_time
        vz0 = (dz - 0.5 * gz * flight_time**2) / flight_time
        
        # 속도 범위 확인 및 조정
        max_vy = 2.0
        max_vz = 8.0
        
        if abs(vy) > max_vy or abs(vz0) > max_vz:
            required_time_vy = abs(dy) / max_vy if dy != 0 else 0
            flight_time = max(flight_time, required_time_vy)
            
            for _ in range(10):
                vz0_test = (dz - 0.5 * gz * flight_time**2) / flight_time
                if abs(vz0_test) <= max_vz:
                    break
                flight_time *= 1.1
            
            vx = abs(dx) / flight_time
            vy = dy / flight_time
            vz0 = (dz - 0.5 * gz * flight_time**2) / flight_time
        
        vy = np.clip(vy, -max_vy, max_vy)
        vz0 = np.clip(vz0, -max_vz, max_vz)
        vx = np.clip(vx, -3.5, -1.8)
        
        print(f"Velocity: vx={vx:.4f}, vy={vy:.4f}, vz0={vz0:.4f}")
        print(f"Flight time: {flight_time:.4f}s")
        
        # 환경 리셋 및 공 위치/속도 설정
        env.reset(seed=test_idx * 100)
        
        # 공 위치 설정
        ball_qpos_start = 7
        env.data.qpos[ball_qpos_start:ball_qpos_start+3] = ball_start
        env.data.qpos[ball_qpos_start+3:ball_qpos_start+7] = [1, 0, 0, 0]
        
        # 공 속도 설정
        ball_qvel_start = 7
        env.data.qvel[ball_qvel_start:ball_qvel_start+3] = [vx, vy, vz0]
        env.data.qvel[ball_qvel_start+3:ball_qvel_start+6] = [0, 0, 0]
        
        # Forward kinematics
        mujoco.mj_forward(env.model, env.data)
        
        # MuJoCo viewer 실행
        print("Launching MuJoCo viewer... Close window to continue to next test.")
        
        # macOS에서는 mujoco.viewer.launch 사용
        try:
            # mujoco.viewer.launch는 별도 프로세스로 실행되므로 직접 제어 불가
            # 대신 Renderer를 사용해서 이미지를 생성하고 표시
            from mujoco import Renderer
            import matplotlib.pyplot as plt
            import matplotlib.animation as animation
            
            renderer = Renderer(env.model, height=480, width=640)
            
            # 카메라 설정
            camera = mujoco.MjvCamera()
            mujoco.mjv_defaultFreeCamera(env.model, camera)
            
            # 공과 EEF가 보이도록 카메라 조정
            ball_pos_init = env._get_ball_position()
            center_pos = (ball_pos_init + eef_pos) / 2
            camera.lookat = center_pos
            camera.distance = np.linalg.norm(ball_pos_init - eef_pos) * 1.5
            camera.azimuth = 45
            camera.elevation = -20
            
            # 목표 평면 시각화를 위한 site 추가 (MuJoCo에서는 직접 추가 불가, 렌더링에서만 표시)
            target_plane_reached = False
            
            # Figure 생성
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.set_title(f"Test {test_idx + 1}: Ball Throw", fontsize=14, fontweight='bold')
            ax.axis('off')
            
            mujoco.mj_forward(env.model, env.data)
            renderer.update_scene(env.data, camera=camera)
            img = renderer.render()
            im = ax.imshow(img)
            
            target_x = eef_pos[0]
            dt = env.model.opt.timestep
            max_steps = int(2.0 / dt)
            
            def animate(frame):
                nonlocal env, target_x, target_pos, target_y_range, target_z_range
                
                if frame < max_steps:
                    mujoco.mj_step(env.model, env.data)
                    
                    ball_pos_curr = env._get_ball_position()
                    
                    # 카메라 업데이트
                    center_pos = (ball_pos_curr + eef_pos) / 2
                    camera.lookat = center_pos
                    camera.distance = max(np.linalg.norm(ball_pos_curr - eef_pos) * 1.5, 1.0)
                    
                    renderer.update_scene(env.data, camera=camera)
                    img = renderer.render()
                    im.set_array(img)
                    
                    # 목표 평면 통과 확인 (x = target_x, y ±0.3, z ±0.3)
                    if not target_plane_reached and ball_pos_curr[0] <= target_x:
                        in_y_range = target_y_range[0] <= ball_pos_curr[1] <= target_y_range[1]
                        in_z_range = target_z_range[0] <= ball_pos_curr[2] <= target_z_range[1]
                        
                        if in_y_range and in_z_range:
                            # 공이 목표 평면 범위에 들어옴 - 멈춤
                            target_plane_reached = True
                            # 공 속도를 0으로 설정
                            ball_qvel_start = 7
                            env.data.qvel[ball_qvel_start:ball_qvel_start+6] = 0
                            
                            dist_from_target = np.linalg.norm(ball_pos_curr - target_pos)
                            status = "SUCCESS"
                            ax.set_title(f"Test {test_idx + 1}: {status} - Distance: {dist_from_target:.4f}m (STOPPED)", 
                                       fontsize=12, fontweight='bold', color='green')
                        else:
                            dist_from_target = np.linalg.norm(ball_pos_curr - target_pos)
                            status = "OUT OF RANGE"
                            ax.set_title(f"Test {test_idx + 1}: {status} - Distance: {dist_from_target:.4f}m", 
                                       fontsize=12, fontweight='bold', color='red')
                    
                    if ball_pos_curr[2] < 0.1:
                        ax.set_title(f"Test {test_idx + 1}: HIT GROUND", fontsize=12, fontweight='bold', color='red')
                    
                    # 목표 평면에 도달했으면 더 이상 시뮬레이션 진행하지 않음
                    if target_plane_reached:
                        return [im]
                
                return [im]
            
            anim = animation.FuncAnimation(fig, animate, interval=int(dt*1000), blit=True, repeat=False)
            plt.show(block=True)
            plt.close(fig)
            
        except Exception as e:
            print(f"Error with viewer: {e}")
            print("Running simulation without viewer...")
            
            # Fallback: 시뮬레이션만 실행
            target_x = eef_pos[0]
            dt = env.model.opt.timestep
            max_steps = int(2.0 / dt)
            
            for step in range(max_steps):
                mujoco.mj_step(env.model, env.data)
                ball_pos_curr = env._get_ball_position()
                
                if ball_pos_curr[0] <= target_x:
                    in_y_range = target_y_range[0] <= ball_pos_curr[1] <= target_y_range[1]
                    in_z_range = target_z_range[0] <= ball_pos_curr[2] <= target_z_range[1]
                    dist_from_target = np.linalg.norm(ball_pos_curr - target_pos)
                    
                    if in_y_range and in_z_range:
                        print(f"  ✓ SUCCESS! Distance: {dist_from_target:.4f}m")
                    else:
                        print(f"  ✗ OUT OF RANGE. Distance: {dist_from_target:.4f}m")
                    break
                
                if ball_pos_curr[2] < 0.1:
                    print(f"  ✗ HIT GROUND")
                    break
                target_x = eef_pos[0]
                dt = env.model.opt.timestep
                max_steps = int(2.0 / dt)
                
                for step in range(max_steps):
                    # MuJoCo step
                    mujoco.mj_step(env.model, env.data)
                    
                    # Viewer sync
                    viewer.sync()
                    
                    ball_pos_curr = env._get_ball_position()
                    
                    # 목표 평면 통과 확인
                    if ball_pos_curr[0] <= target_x:
                        in_y_range = target_y_range[0] <= ball_pos_curr[1] <= target_y_range[1]
                        in_z_range = target_z_range[0] <= ball_pos_curr[2] <= target_z_range[1]
                        dist_from_target = np.linalg.norm(ball_pos_curr - target_pos)
                        
                        if in_y_range and in_z_range:
                            print(f"  ✓ SUCCESS! Distance: {dist_from_target:.4f}m")
                        else:
                            print(f"  ✗ OUT OF RANGE. Distance: {dist_from_target:.4f}m")
                        break
                    
                    if ball_pos_curr[2] < 0.1:
                        print(f"  ✗ HIT GROUND")
                        break
                    
                    # Frame rate control
                    time.sleep(dt)
                    
                    if not viewer.is_running():
                        break
        except AttributeError:
            print("Error: mujoco.viewer.launch_passive not available.")
            print("Running simulation without viewer...")
            
            # Fallback: 시뮬레이션만 실행
            target_x = eef_pos[0]
            dt = env.model.opt.timestep
            max_steps = int(2.0 / dt)
            
            for step in range(max_steps):
                mujoco.mj_step(env.model, env.data)
                ball_pos_curr = env._get_ball_position()
                
                if ball_pos_curr[0] <= target_x:
                    in_y_range = target_y_range[0] <= ball_pos_curr[1] <= target_y_range[1]
                    in_z_range = target_z_range[0] <= ball_pos_curr[2] <= target_z_range[1]
                    dist_from_target = np.linalg.norm(ball_pos_curr - target_pos)
                    
                    if in_y_range and in_z_range:
                        print(f"  ✓ SUCCESS! Distance: {dist_from_target:.4f}m")
                    else:
                        print(f"  ✗ OUT OF RANGE. Distance: {dist_from_target:.4f}m")
                    break
                
                if ball_pos_curr[2] < 0.1:
                    print(f"  ✗ HIT GROUND")
                    break
    
    env.close()
    print("\n" + "="*60)
    print("Rendering complete!")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Render ball throwing in MuJoCo viewer")
    parser.add_argument("--n_tests", type=int, default=3, help="Number of tests to render")
    args = parser.parse_args()
    
    render_ball_throw(n_tests=args.n_tests)

