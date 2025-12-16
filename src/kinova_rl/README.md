# Kinova RL Package - Ball Catching

Reinforcement Learning for Kinova Gen3 ball catching using MuJoCo simulation.

## TODO 체크리스트

- [ ] 1. Kinova + 공이 있는 MuJoCo MJCF 완성
- [ ] 2. Reset 함수에서 공 초기 위치/속도 랜덤 샘플링
- [ ] 3. get_obs()에 joint 상태 + 공 p_t, p_{t-1} 포함
- [ ] 4. Stage 1 tracking 환경 + PPO로 학습
- [ ] 5. Stage 2 catching 환경에서 weight 로드 후 fine-tune
- [ ] 6. 성공률 60~80% 정도 나오면 rendering script로 영상 제작

## 구조

```
kinova_rl/
├── __init__.py
├── mujoco_env.py          # MuJoCo 환경 (Stage 1 & 2)
├── train.py               # PPO 학습 스크립트
├── render.py              # 영상 제작 스크립트
└── assets/
    └── gen3_ball_catch.xml # MuJoCo MJCF 파일
```

## Stage 1: Tracking

- 목표: 공을 추적하는 것 (catching 없음)
- Reward: 공과 EEF 사이 거리 최소화
- Episode 종료: 공이 바닥에 떨어지거나 시간 초과

## Stage 2: Catching

- 목표: 공을 잡는 것
- Reward: 공을 잡으면 큰 보상
- Episode 종료: 공을 잡거나 공이 바닥에 떨어지거나 시간 초과
- 초기화: Stage 1에서 학습된 weight 로드

