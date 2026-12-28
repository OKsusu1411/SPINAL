# solution.md — ARL v4 best trial(trial_000) 보상 가중치를 G1-gait 기본값에 반영

상태: **APPLIED (작업 트리만 수정, commit 안 함, 학습 안 함).**
- 학습 불안정 해결안(action clip, AISL-RL 정규화 갱신 시점 수정)은 사용자 결정으로 적용하지 않았습니다.
  해당 문서 백업: `/tmp/claude-1000/-home-aisl-Repos-SPINAL/aad0b56a-7975-49da-a1cb-d9694a213996/scratchpad/solution_instability_proposal_backup.md`
- ARL v4는 학습 3/6에서 종료했습니다(STOP 유지, feedback.md에 기록).

## Conclusion

- 사용자 요청에 따라 ARL v4 best trial(`trial_000`, `best.json`)의 보상 가중치를 `G1_gait_env_cfg.py` 기본값으로 반영했습니다.
- 30개 항목 중 13개가 달랐고, 반영 후 `best.json`과 30개 모두 일치함을 스크립트로 확인했습니다. `py_compile`도 통과했습니다.
- 보상 수식, 관측, 종료 조건은 바꾸지 않았습니다. 이제 `--arl-weights` 없이 학습해도 trial_000과 같은 가중치가 적용됩니다.

## Logic

- trial_000은 v4에서 유일하게 하드 게이트를 모두 통과했고, 지표가 가장 좋았습니다.
  - 속도 0.125, yaw 0.145, 넘어짐 0/16, 회복 8/14
- 다만 trial_000 학습 후반(48k~64k)에도 arm action 폭주와 정규화 통계 오염이 있었습니다. 같은 설정으로 재학습할 때 참고하십시오.
- ARL은 이 가중치를 `--arl-weights` override로만 주입했으므로, 소스 기본값은 v3 이전 값으로 남아 있었습니다.

## Code

`src/nominal_policy/envs/G1/G1_gait/G1_gait_env_cfg.py` (`G1GaitEnvCfg`, 44~96행)

| 항목 | 이전 | 적용 |
|---|---|---|
| `w_lin_vel_z` | 0.1 | 0.3 |
| `w_deviation_arm` | 1.0e-2 | 0.035 |
| `w_deviation_torso` | 1.0e-2 | 0.3 |
| `w_action_rate` | 1.0e-1 | 0.2 |
| `w_arm_track_ang_vel` | 0.0 | 1.0 |
| `w_arm_pose_stand` | 0.0 | 0.5 |
| `w_arm_ang_momentum` | 0.0 | 0.3 |
| `ang_momentum_scale` | 1.0 | 1.4 |
| `w_track_lin_vel` | 5.0 | 6.0 |
| `w_deviation_hip` | 1.0e-2 | 0.1 |
| `w_single_contact` | 4.0 | 0.4 |
| `w_feet_air_time` | 4.0 | 6.0 |
| `air_time_threshold` | 0.5 | 0.65 |

- 나머지 17개는 이미 같았습니다: `w_upright` 2.0, `w_track_height` 1.0, `w_ang_vel_xy` 0.1, `w_termination` 200, `w_limits` 10, `w_joint_torque_limit` 1e-5, `w_joint_torque` 1e-7, `w_joint_vel` 1e-4, arm scale 3종 1.0, `w_arm_track_lin_vel` 0, `arm_pose_stand_scale` 0.25, `w_support_xy` 0, `w_track_ang_vel` 4.0, `z_c` 0.75, `single_contact_window` 0.3.
- 주석 2줄 수정: arm 계수 블록의 "defaults preserve the original reward" → "ARL v4 trial_000 values". `w_arm_track_*`의 "(off by default)"는 삭제(이제 ang_vel이 켜져 있음).
- `G1GaitPlayEnvCfg`는 이 가중치를 override하지 않으므로 play에도 같은 값이 적용됩니다.
