# G1 gait 발 접촉 센서와 체공 보상 진단

## Conclusion

Isaac Sim에서 G1 두 대를 실행해 좌우 발목의 접촉 센서 바인딩과 접촉력 보고를 확인했다. 재현한 보상 누락은 `compute_first_contact()`의 시간 비교에서 발생했다. 제어 스텝의 첫 물리 서브스텝에 닿은 발이 `0.020000458 s` 동안 접촉한 것으로 계산되면, 기본 허용 오차 `1e-8 s`로는 `0.02 s` 제어 스텝 안의 착지로 인식하지 못한다.

`G1_gait_env.py`에서 비교 허용 오차를 물리 스텝의 절반으로 설정하고, 센서가 체공 시간을 기록한 착지만 보상에 반영한다. 학습 로그에는 착지 빈도와 착지 직전 체공 시간을 확인할 수 있는 지표 두 개를 추가한다.

## Logic

- `AISL-RL/src/lib/env/G1/base/G1_base_env.py:65–81`은 등록된 센서에서 발목 인덱스를 찾는다. `G1_base_env_cfg.py:105–111`의 프림 패턴과 `track_air_time=True`, `AISL-RL/src/lib/assets/robots/G1/G1_23dof.py:138–142`의 `activate_contact_sensors=True`를 확인했다. 실행 시 센서 인덱스 6과 12에 좌우 `ankle_roll_link`가 매핑됐다. 두 환경의 네 발목 모두 `PhysxContactReportAPI`와 반지름 5 mm인 활성 구형 콜라이더 네 개를 가졌다. 접촉력 텐서는 `(2, 24, 3)`, `float32`, `cuda:0`이었다. [Isaac Lab 2.3 접촉 센서 API](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/api/lab/isaaclab.sensors.html)
- 물리 스텝은 5 ms, 제어 스텝은 20 ms다. `AISL-RL/src/lib/env/env.py:435–458`에서 매 물리 스텝에 센서를 갱신하고, 제어 스텝 끝에 보상을 계산한 뒤 종료된 환경을 리셋한다. 설치된 Isaac Lab은 `float32` 타임스탬프의 차이로 접촉 시간을 누적하며, `compute_first_contact()`는 `0 < current_contact_time < step_dt + abs_tol`을 검사한다. 2.5 ms의 허용 오차는 20 ms 경계의 반올림 오차를 포함하며 다음 물리 스텝에 해당하는 25 ms와는 구분된다. [로컬 ContactSensor 구현](/home/oksusu/Repos/IsaacLab/source/isaaclab/isaaclab/sensors/contact_sensor/contact_sensor.py:182)
- 센서의 `current_contact_time`은 접촉 유지 시간이다. 보상에는 착지 시점의 `last_air_time`이 들어간다. 현재 보상은 착지한 발마다 `last_air_time - 0.8 s`를 더하고, 학습에서 체공 보상 가중치 `2.0`을 곱한다. 체공 시간이 약 0.305초인 양발 착지의 원시 보상은 약 `-0.990`이다. 착지 사이에는 0이며, 학습 스크립트는 원시 보상을 환경과 기록 구간의 스텝에 걸쳐 평균한다. [학습 로그 집계](/home/oksusu/Repos/SPINAL/src/nominal_policy/main/train.py:344)
- 리셋 직후 이미 지면에 있는 발은 `first_contact=True`이면서 `last_air_time=0`일 수 있다. 실험에서 양발의 초기 접촉이 환경마다 원시 보상 `-1.6`을 만들었다. `last_air_time > 0`일 때만 보상에 넣으면 측정된 체공을 마친 착지만 집계된다.
- 설치된 Isaac Sim 5.1.0, Isaac Lab 0.53.1, PyTorch 2.7.0+cu128에서 GPU headless로 검증했다. 행동 입력을 0으로 두고 로봇의 높이를 제어해 두 발을 띄웠다가 착지시켰다. 지지 중에는 발별 약 144–156 N, 공중에서는 0 N이었다. 늦은 착지에서는 약 72–83 N과 정상적인 `last_air_time`을 확인했지만 첫 물리 서브스텝에 닿은 발 8건이 누락됐다. 해당 실행의 비교 계산에서 허용 오차를 적용하면 착지 12건을 모두 검출했다.
- 아래 코드 조각을 별도 검증 프로세스의 메모리에서 실제 `_get_rewards()`에 넣고, 제어 스텝 내 네 물리 서브스텝에 각각 착지시켰다. 체공 후 착지 12건을 모두 한 번씩 집계했고 다음 제어 스텝에서는 중복이 없었다. 늦은 양발 착지에서 기존 보상 0이 약 `+2.010`으로 계산됐고, 초기 지지 상태 보상은 `-1.6`에서 0으로 바뀌었다. 두 진단 지표도 실제 착지와 대조했다.
- 검증 범위는 두 환경의 평지 착지와 제어 스텝 끝까지 이어진 접촉이다. 사용자 학습 체크포인트의 착지 분포와 보상 추세는 확인하지 못했다. `0.8 s`가 실제 보행에 적절한지는 학습 궤적의 착지 시 체공 시간 분포를 보고 판단한다.

재현 명령은 다음과 같다. URDF 변환 결과는 임시 경로에 생성했다.

```bash
cd /tmp/spinal-gait-contact.MKDkqS
/home/oksusu/Apps/miniconda3/envs/isaaclab/bin/python -B probe_late.py G1-gait
/home/oksusu/Apps/miniconda3/envs/isaaclab/bin/python -B probe_candidate.py G1-gait
```

[기존 코드 실행 로그](/tmp/spinal-gait-contact.MKDkqS/probe_late.log:105) · [수정안 실행 로그](/tmp/spinal-gait-contact.MKDkqS/probe_candidate.log:106)

## Code

`src/nominal_policy/envs/G1/G1_gait/G1_gait_env.py:317–327`의 체공 보상 블록을 아래 코드로 교체한다. 두 발의 마스크는 `[환경 수, 2]`이며, 발별 점수를 합쳐 환경별 보상을 만든다.

```python
        # Feet airtime
        # Allow substep timestamp rounding at the control-step boundary.
        first_contact = self.contact_sensors.compute_first_contact(
            self.step_dt, abs_tol=0.5 * self.physics_dt
        )[:, self.ankle_contact_roll_link_ids]
        last_air_time = self.contact_sensors.data.last_air_time[:, self.ankle_contact_roll_link_ids]
        # Require a recorded swing before scoring a touchdown.
        touchdown = first_contact & (last_air_time > 0.0)
        air_time_rewards = ((last_air_time - self.cfg.air_time_threshold) * touchdown).sum(dim=-1)
```

같은 파일 `:425`의 `Leg_Feet_Air_Time` 항목 바로 아래에 두 줄을 추가한다. 첫 값은 두 발 중 이번 스텝에 체공을 마치고 착지한 비율이다. 둘째 값은 착지한 발의 직전 체공 시간 합을 두 발로 나눈 값이다. 동일한 기록 구간에서 둘째 지표를 첫째 지표로 나누면 착지 건당 평균 체공 시간(초)이 된다.

```python
            "Diagnostics / Feet_Touchdown_Fraction": touchdown.float().mean(dim=-1),
            "Diagnostics / Feet_Touchdown_Air_Time_s": (last_air_time * touchdown).mean(dim=-1),
```
