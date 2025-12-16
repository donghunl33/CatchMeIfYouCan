#!/usr/bin/env python3
"""
Test ball throwing: 공이 정확히 EEF 위치로 들어오는지 테스트
공 초기 위치: x=2.7m, y=0, z=0
목표: EEF 기준 y ±0.5m, z ±0.5m 범위
"""

import numpy as np
import mujoco
from .mujoco_env import KinovaBallCatchMuJoCoEnv
import matplotlib.pyplot as plt


def test_ball_throw(n_tests=10, visualize=True):
    """공 던지기 테스트"""
    
    env = KinovaBallCatchMuJoCoEnv(stage='tracking', render_mode=None)
    
    # EEF 초기 위치 확인
    obs, info = env.reset(seed=42)
    eef_pos = env._get_eef_position()
    print(f"Initial EEF position: x={eef_pos[0]:.4f}, y={eef_pos[1]:.4f}, z={eef_pos[2]:.4f}")
    
    # 목표 범위: EEF 기준 y ±0.3m, z는 EEF z 이상 (공이 땅에 떨어지지 않도록)
    target_y_range = [eef_pos[1] - 0.3, eef_pos[1] + 0.3]
    target_z_range = [eef_pos[2], eef_pos[2] + 0.3]  # 최소값을 EEF z로 설정
    
    print(f"Target range: y=[{target_y_range[0]:.4f}, {target_z_range[1]:.4f}], z=[{target_z_range[0]:.4f}, {target_z_range[1]:.4f}]")
    print("\n" + "="*60)
    
    success_count = 0
    results = []
    
    for test_idx in range(n_tests):
        # 목표 위치: EEF 기준 y ±0.5m, z ±0.5m 범위 내 랜덤
        target_y = np.random.uniform(*target_y_range)
        target_z = np.random.uniform(*target_z_range)
        target_pos = np.array([eef_pos[0], target_y, target_z])
        
        # 공 초기 위치: x=2.4m, y=0, z=0.5 (최고 높이 제약 고려)
        ball_start = np.array([2.4, 0.0, 0.5])
        
        # 물리학적으로 계산된 초기 속도
        gravity = env.model.opt.gravity
        gz = gravity[2]  # z 방향 중력
        
        dx = target_pos[0] - ball_start[0]  # 약 -2.7m
        dy = target_pos[1] - ball_start[1]  # target_y
        dz = target_pos[2] - ball_start[2]  # target_z
        
        # vx 선택 및 최고 높이 제약 고려
        # 최고 높이: z_max = z0 + vz0^2 / (2*|g|) <= 1.4m
        # z0 = 0.5m이므로, vz0^2 / (2*9.81) <= 0.9m
        # vz0 <= sqrt(0.9 * 2 * 9.81) = sqrt(17.658) ≈ 4.2 m/s
        
        max_z_allowed = 1.4
        z0 = ball_start[2]
        max_vz0_for_height = np.sqrt(2 * abs(gz) * (max_z_allowed - z0))
        
        desired_flight_time = np.random.uniform(0.7, 1.1)
        vx = abs(dx) / desired_flight_time
        vx = np.clip(vx, -3.5, -1.8)
        flight_time = abs(dx / vx)
        
        vy = dy / flight_time
        vz0 = (dz - 0.5 * gz * flight_time**2) / flight_time
        
        # 속도 범위 확인 및 조정 (최고 높이 제약 포함)
        max_vy = 2.0
        max_vz = min(8.0, max_vz0_for_height)  # 최고 높이 제약 적용
        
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
        
        # 최종 속도 범위 제한
        vy = np.clip(vy, -max_vy, max_vy)
        vz0 = np.clip(vz0, -max_vz, max_vz)
        vx = np.clip(vx, -3.5, -1.8)
        
        # 최종 최고 높이 확인 및 조정
        if vz0 > 0:
            t_peak = vz0 / abs(gz)
            z_max = z0 + vz0 * t_peak - 0.5 * gz * t_peak**2
            if z_max > max_z_allowed:
                # vz0를 줄여서 최고 높이 제약 만족
                vz0_adjusted = np.sqrt(2 * abs(gz) * (max_z_allowed - z0))
                vz0 = min(abs(vz0), vz0_adjusted)
        
        # 환경 리셋 및 공 위치/속도 설정
        env.reset(seed=test_idx * 100)
        
        # 공 위치 설정
        ball_qpos_start = 7
        env.data.qpos[ball_qpos_start:ball_qpos_start+3] = ball_start
        env.data.qpos[ball_qpos_start+3:ball_qpos_start+7] = [1, 0, 0, 0]  # Identity quaternion
        
        # 공 속도 설정
        ball_qvel_start = 7
        env.data.qvel[ball_qvel_start:ball_qvel_start+3] = [vx, vy, vz0]
        env.data.qvel[ball_qvel_start+3:ball_qvel_start+6] = [0, 0, 0]  # No angular velocity
        
        # Forward kinematics
        mujoco.mj_forward(env.model, env.data)
        
        # 시뮬레이션: 공이 목표 평면(x=eef_x)을 통과할 때까지
        dt = env.model.opt.timestep
        ball_trajectory = []
        target_x = eef_pos[0]
        max_steps = int(2.0 / dt)  # 최대 2초까지 시뮬레이션
        
        for step in range(max_steps):
            # MuJoCo step
            mujoco.mj_step(env.model, env.data)
            
            ball_pos_curr = env._get_ball_position()
            ball_trajectory.append(ball_pos_curr.copy())
            
            # 목표 평면 통과 확인
            if ball_pos_curr[0] <= target_x:
                # 목표 범위 내에 있는지 확인
                in_y_range = target_y_range[0] <= ball_pos_curr[1] <= target_y_range[1]
                in_z_range = target_z_range[0] <= ball_pos_curr[2] <= target_z_range[1]
                in_range = in_y_range and in_z_range
                
                dist_from_target = np.linalg.norm(ball_pos_curr - target_pos)
                
                if in_range:
                    success_count += 1
                    status = "✓ SUCCESS"
                else:
                    status = "✗ OUT OF RANGE"
                
                results.append({
                    'test_idx': test_idx + 1,
                    'target': target_pos,
                    'actual': ball_pos_curr,
                    'distance': dist_from_target,
                    'in_range': in_range,
                    'in_y_range': in_y_range,
                    'in_z_range': in_z_range,
                    'steps': step,
                    'time': step * dt,
                })
                
                print(f"Test {test_idx+1}: {status}")
                print(f"  Target:     y={target_pos[1]:.4f}, z={target_pos[2]:.4f}")
                print(f"  Actual:     y={ball_pos_curr[1]:.4f}, z={ball_pos_curr[2]:.4f}")
                print(f"  Distance:   {dist_from_target:.4f} m")
                print(f"  In range:   y={in_y_range}, z={in_z_range}")
                print(f"  Time:       {step*dt:.3f} s")
                break
            
            if ball_pos_curr[2] < 0.1:  # 땅에 떨어짐
                results.append({
                    'test_idx': test_idx + 1,
                    'target': target_pos,
                    'actual': ball_pos_curr,
                    'distance': float('inf'),
                    'in_range': False,
                    'in_y_range': False,
                    'in_z_range': False,
                    'steps': step,
                    'time': step * dt,
                })
                print(f"Test {test_idx+1}: ✗ HIT GROUND")
                print(f"  Position: x={ball_pos_curr[0]:.4f}, y={ball_pos_curr[1]:.4f}, z={ball_pos_curr[2]:.4f}")
                break
        else:
            results.append({
                'test_idx': test_idx + 1,
                'target': target_pos,
                'actual': ball_trajectory[-1] if ball_trajectory else None,
                'distance': float('inf'),
                'in_range': False,
                'in_y_range': False,
                'in_z_range': False,
                'steps': 500,
                'time': 500 * dt,
            })
            print(f"Test {test_idx+1}: ✗ TIMEOUT")
    
    # 결과 요약
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Total tests: {n_tests}")
    print(f"Success: {success_count}/{n_tests} ({100*success_count/n_tests:.1f}%)")
    
    if results:
        distances = [r['distance'] for r in results if r['distance'] != float('inf')]
        if distances:
            print(f"Average distance: {np.mean(distances):.4f} m")
            print(f"Min distance: {np.min(distances):.4f} m")
            print(f"Max distance: {np.max(distances):.4f} m")
    
    # 시각화
    if visualize and results:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Y-Z 평면 (목표 범위 표시)
        ax = axes[0, 0]
        for r in results:
            if r['actual'] is not None:
                color = 'green' if r['in_range'] else 'red'
                ax.scatter(r['actual'][1], r['actual'][2], c=color, alpha=0.6, s=50)
                ax.scatter(r['target'][1], r['target'][2], c='blue', marker='x', s=100, linewidths=2)
        
        # 목표 범위 사각형
        rect = plt.Rectangle(
            (target_y_range[0], target_z_range[0]),
            target_y_range[1] - target_y_range[0],
            target_z_range[1] - target_z_range[0],
            fill=False, edgecolor='blue', linewidth=2, linestyle='--'
        )
        ax.add_patch(rect)
        ax.set_xlabel('Y (m)')
        ax.set_ylabel('Z (m)')
        ax.set_title('Ball Landing Positions (Y-Z plane)')
        ax.grid(True, alpha=0.3)
        ax.legend(['Success', 'Failed', 'Target', 'Range'])
        
        # X-Y 평면
        ax = axes[0, 1]
        for r in results:
            if r['actual'] is not None:
                color = 'green' if r['in_range'] else 'red'
                ax.scatter(r['actual'][0], r['actual'][1], c=color, alpha=0.6, s=50)
        ax.axvline(x=eef_pos[0], color='blue', linestyle='--', linewidth=2, label='Target plane')
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_title('Ball Trajectory (X-Y plane)')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # X-Z 평면
        ax = axes[1, 0]
        for r in results:
            if r['actual'] is not None:
                color = 'green' if r['in_range'] else 'red'
                ax.scatter(r['actual'][0], r['actual'][2], c=color, alpha=0.6, s=50)
        ax.axvline(x=eef_pos[0], color='blue', linestyle='--', linewidth=2, label='Target plane')
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Z (m)')
        ax.set_title('Ball Trajectory (X-Z plane)')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # 거리 분포
        ax = axes[1, 1]
        distances = [r['distance'] for r in results if r['distance'] != float('inf')]
        if distances:
            ax.hist(distances, bins=20, edgecolor='black', alpha=0.7)
            ax.set_xlabel('Distance from Target (m)')
            ax.set_ylabel('Frequency')
            ax.set_title('Distance Distribution')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('ball_throw_test.png', dpi=150, bbox_inches='tight')
        print(f"\nVisualization saved to: ball_throw_test.png")
        plt.show()
    
    env.close()
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Test ball throwing accuracy")
    parser.add_argument("--n_tests", type=int, default=10, help="Number of tests")
    parser.add_argument("--no-viz", action="store_true", help="Disable visualization")
    args = parser.parse_args()
    
    test_ball_throw(n_tests=args.n_tests, visualize=not args.no_viz)

