# Codex–Claude 자동 RL Reward Shaping

## Conclusion

현재 SPINAL에 독립적인 정책 평가 모듈과 실험 실행 인터페이스를 추가한다. Codex는 학습 실행, 결과 분석, 다음 실험 결정 및 검증을 담당하고 Claude는 보행 문제의 원인 분석과 보상 설계를 담당한다. Python은 학습과 평가를 결정된 조건대로 실행하고 결과를 저장한다.

첫 적용 대상은 `G1-gait`, MAPPO, Shared model이다. 현재 등록된 환경은 실제로 23개 관절(arm 11, leg 12), 제어 주기 0.02초, 에피소드 길이 10초를 사용한다. `G1-gait-phase`에도 같은 물리적 평가지표를 향후 적용할 수 있다. 초기 보상은 현재 작업 트리의 값을 그대로 baseline으로 사용한다.

1. 먼저 보상 가중치와 독립된 평가기를 구현한다.
2. 학습 실행마다 seed, timestep, 보상 설정, 체크포인트와 평가 결과를 저장한다.
3. 동일 조건의 baseline 및 candidate를 비교해 실제 보행 성능의 개선 여부를 판단한다.
4. 승인된 실험 예산과 파라미터 범위에서 Codex가 반복 실행한다. 보상 수식 수정은 global AGENTS.md에 따라 `consult.md`에 근거와 코드안을 제시하고 승인받아 적용한다.

## Logic

### 1. 자동 실행 구조

```mermaid
flowchart TD
    A[Initial reward configuration] --> B[Train baseline]
    B --> C[Fixed checkpoint evaluation]
    C --> D[Metric report and diagnostics]
    D --> E[Codex analysis]
    E --> F[Claude reward hypothesis]
    F --> G[Codex review and candidate config]
    G --> H[Train candidate]
    H --> I[Same evaluation protocol]
    I --> J{Acceptance criteria met?}
    J -->|Yes| K[Update best candidate]
    J -->|No| L[Keep best candidate]
    K --> M{Budget or goal reached?}
    L --> M
    M -->|No| E
    M -->|Yes| N[Final report and checkpoint]
```

| 담당 | 수행 작업 |
| --- | --- |
| Codex | 실험 예산 관리, 프로세스 실행 및 종료 확인, TensorBoard/JSON 결과 분석, 가설 검증, 후보 채택 및 최종 보고 |
| Claude Code | 문제가 되는 reward term과 물리적 행동의 관계 분석, 수정 가설 작성, 승인된 범위의 코드 작성 |
| Python runner | 정해진 train/eval 명령 호출, 종료 코드와 체크포인트 확인, 실행 기록 저장 |
| Evaluation module | 고정된 평가 조건에서 보상과 독립적으로 정책 성능 산출 |

Codex에게 한 번에 반복 학습을 지시할 때 `max_trials`, `training_steps`, `num_envs`, `gpu_time_budget`, `allowed_reward_parameters`, `acceptance_criteria`를 승인한다. 학습이나 평가 실패 시 해당 후보 상태를 `failed`로 기록하고 best policy는 유지한다. 프로세스 재시작 시 저장된 결과를 읽어 완료된 실험을 재사용한다. Claude의 제안에는 원인 가설, 변경할 수식 또는 파라미터 하나, 예상 metric 변화와 비교 실험을 포함한다.

### Codex–Claude 실험 반복 방식

실험 초기에는 별도의 agent orchestration 패키지 없이 Codex 세션이 반복을 관리한다. Claude Code를 현재 terminal pane에서 실행하고 두 agent는 동일한 trial 디렉터리의 파일을 읽는다. Codex는 다음 순서로 작업한다.

1. `run_trial()` 실행 후 프로세스 종료와 `results.json` 완성을 확인한다.
2. 최근 학습 곡선, scenario별 평가, best trial과의 차이를 분석한다.
3. Claude에게 baseline과 candidate의 보고서, 관련 reward 수식, 허용된 변경 범위를 전달한다. Claude가 분석 및 다음 가설을 작성한다.
4. Codex가 가설을 검토하고 승인 범위 안의 `proposal.json`을 작성해 다음 실험을 수행한다.
5. 고정 평가 기준으로 후보를 채택하거나 기각하고, 예산 소진 시 최종 checkpoint와 실험 이력을 보고한다.

실험 중에는 실제 프로세스 상태를 확인해 하나의 GPU에서 학습과 평가가 동시에 시작되지 않게 한다. Codex/Claude 세션이 중단되어도 저장한 trial 이력으로 마지막 완료된 실험부터 이어갈 수 있다. 향후 agent 자동 호출이 필요하면 동일한 파일 인터페이스를 사용하는 방식으로 확장한다.

### 2. 평가 프로토콜

학습 reward는 최적화 목적이며 가중치와 수식을 수정하면 scale도 달라진다. 정책 채택은 단위가 고정된 물리적 지표로 판단한다. 기존 `G1_gait_phase_plotter.py:74–116`에 velocity RMSE, tilt, swing/stance, cadence, 발 속도 등이 이미 구현되어 있으므로 해당 정의를 공통 지표의 출발점으로 사용한다.

| 조건 | 초기 제안 |
| --- | --- |
| Evaluation task | `G1-gait`, deterministic inference |
| 명령 속도 (m/s) | `(0.4, 0)`, `(0.8, 0)`, `(1.2, 0)`, `(0.8, -0.5)`, `(0.8, 0.5)` |
| 명령 기준 좌표 | 초기 로봇 기준으로 설정한 뒤 world frame에서 유지 |
| Disturbance | 동일 명령에 대해 push 비활성/활성 조건 각각 평가 |
| 평가 seed | 예시 101, 102, 103. 최종 확인에는 별도의 seed 사용 |
| 평가 환경 수 | seed와 scenario당 64개, 첫 에피소드 하나씩 |
| 학습 조건 | 동일 환경 수, rollout 수, 초기화 방식 및 학습 seed |

초기 검증은 2–8개 환경에서 수행하고 실제 학습 예산은 사용자가 결정한다. Baseline과 candidate 모두 동일한 최종 학습 timestep의 체크포인트를 사용한다. 최초 가중치 탐색은 동일 seed의 scratch 학습으로 비교하며 새 보상에 맞지 않는 critic/optimizer 상태를 물려받는 문제와 기존 checkpoint의 영향을 줄인다. 중간 체크포인트로 후보를 선별한 경우 최종 후보에 동일한 전체 학습 예산을 부여한다.

### 3. RL metrics

| 지표 | 수학적 정의 및 단위 | 목표 |
| --- | --- | --- |
| Failure rate | 비정상 종료한 episode / 평가 episode | 감소 |
| Survival time | 종료까지의 제어 스텝 × `step_dt` (s) | 증가 |
| Velocity RMSE | `sqrt(mean(||v_xy - v_cmd_xy||²))` (m/s) | 감소 |
| Heading RMSE | `sqrt(mean(wrap_to_pi(heading_cmd - heading)²))` (rad) | 감소 |
| Tilt RMS | `sqrt(mean(acos(clamp(-gravity_b_z, -1, 1))²))` (rad) | 감소 |
| Left/right swing time | 각 발의 유효 touchdown에서 직전 `last_air_time` (s) | 속도별 목표 범위 |
| Left/right cadence | 각 발의 touchdown 횟수 / episode 시간 (Hz) | 속도별 목표 범위 |
| Alternation ratio | 시간순 단일 발 touchdown 중 반대 발로 교대한 전이 / 전체 유효 전이 | 증가 |
| Single support | 현재 접촉 발이 하나인 스텝의 비율 및 해당 지지 시간 (s) | 목표 범위 |
| Double-flight ratio | 두 발이 모두 공중인 스텝 비율 | 목표 범위 |
| Stance ankle speed | 접촉 상태에서 발목 링크의 수평 이동 속도 RMS (m/s) | 감소 |
| Action rate RMS | `sqrt(mean((a_t - a_(t-1))²)) / step_dt` (1/s, raw action) | 감소 |
| Mechanical work per distance | `sum(abs(torque * joint_vel)) * dt` 적분 / 이동 거리 (J/m) | 감소 |
| Disturbance survival | push 활성 조건의 failure rate와 survival time | 개선 |

실패는 현재 `_get_dones()`가 반환하는 termination 기준이다. 추후 실제 낙상과 각속도 초과를 별도로 집계할 수 있다. 발목 속도는 slip의 대리지표이며, 에너지는 관절 기계적 일의 절댓값 근사치다. Push 이후 회복 시간과 성공률은 고정된 perturbation 시점과 복구 허용 오차를 정의한 뒤 추가한다.

발별 touchdown이 없는 경우 swing time을 `null`로 기록하고 표본 수를 제공한다. 양발 동시 touchdown은 교대에 실패한 전이로 처리한다. 에피소드마다 독립적으로 계산한 뒤 scenario/seed별 평균과 p95를 집계한다. 짧게 생존한 정책이 낮은 tracking error로 채택되는 문제를 막기 위해 failure rate와 survival time을 우선 검사한다.

기존 TensorBoard의 `Task Reward / ...`, `Task Penalty / ...`는 원인 분석에 사용한다. 현재 `Diagnostics / Feet_Touchdown_Air_Time_s`는 착지 없는 스텝에서 0을 포함하는 값이다. 평가기는 착지 이벤트에서 직접 시간을 읽는다. 학습 중 policy/value loss 및 KL도 함께 수집해 학습 실패를 구분한다.

### 4. Candidate 채택 및 reward 수정

초기 baseline 측정 후 허용 오차를 확정한다. 아래는 논의용 초기값이다.

| 순서 | 조건 | 초기 허용 오차 예시 |
| --- | --- | --- |
| 1 | 모든 scenario에서 termination/survival 검사 | failure rate 증가 2%p 이하, 평균 survival 감소 2% 이하 |
| 2 | 명령 추종 성능 보존 | velocity RMSE 증가 5% 이하, heading RMSE 증가 5% 이하 |
| 3 | 안정성/움직임 지표 보존 | tilt RMS 증가 5% 이하, action rate 또는 ankle speed의 악화 검토 |
| 4 | 선택한 목표 개선 | 예시 alternation ratio 0.05 증가 또는 swing asymmetry 10% 감소 |

각 trial은 하나의 가설을 가진다. 예를 들어 좌우 교대가 낮고 한쪽 touchdown 빈도가 거의 0이면 single-support reward가 지속적인 한발 서기를 유도하는지 확인한다. 분석 보고서에 기존 수식, raw metric, 수정 이유, 기대되는 부작용, candidate 설정을 모두 기록한다. 값의 의미와 단위가 명시된 reward 설정만 자동 수정 대상으로 허용한다.

초기에는 `w_single_contact`, `w_feet_air_time`, `single_contact_window`, `air_time_threshold`, `w_action_rate`, `w_track_lin_vel` 등 사용자가 승인한 가중치 및 threshold만 탐색한다. 새로운 수식이 필요하면 기존 global AGENTS.md의 consult 승인 절차를 따른다.

### 5. 실험 결과 구조

```text
logs/reward_shaping/<experiment_id>/
    experiment.json
    trials/
        000_baseline/
            proposal.json
            train/agent_<step>.pt
            train/events.out.tfevents.*
            train.log
            eval/<scenario>_<seed>.json
            decision.json
        001_candidate/
            ...
    best.json
```

`experiment.json`에는 평가 조건, seed, 허용 범위, 예산, 소스 및 AISL-RL 버전(작업 트리의 diff 포함), baseline 설정을 저장한다. `proposal.json`은 Claude/Codex의 가설과 reward override를 기록한다. `decision.json`은 scenario별 비교와 채택 여부를 기록한다. `best.json`에는 채택된 trial과 체크포인트 경로를 기록한다. 실험별 디렉터리를 새로 만들어 이전 결과를 보존한다.

## Code

아래는 최초 구현 단계의 변경 코드안이다. 각 라인 번호는 현재 checkout 기준이며, 소스 코드는 아직 수정하지 않았다.

### 1. `src/nominal_policy/envs/G1/G1_gait/G1_gait_env_cfg.py:18` — 평가용 데이터 수집 설정

```python
    collect_metrics: bool = False  # Collect physical metrics during evaluation.
```

### 2. `src/nominal_policy/envs/G1/G1_gait/G1_gait_env.py:28,458` — 리셋 전 물리 데이터 수집

`__init__()`의 `super().__init__()` 다음에 평가 전용 좌우 발 인덱스를 추가한다. 관절/센서의 순서가 일치하는지 이름을 통해 보장한다.

```python
        if cfg.collect_metrics:
            feet = ["left_ankle_roll_link", "right_ankle_roll_link"]
            self.metric_foot_ids, _ = self._robot.find_bodies(feet, preserve_order=True)
            self.metric_contact_ids, _ = self.contact_sensors.find_bodies(feet, preserve_order=True)
```

`_get_dones()`의 `return died, time_out` 직전에 아래를 추가한다. AISL-RL `src/lib/env/env.py:451–458`에서 `_get_dones()` 이후 reward를 계산하고 자동 리셋하기 때문에, 이 지점에서 마지막 물리 상태를 저장한다. `prev_actions`도 아직 이전 값을 보존한다.

```python
        if self.cfg.collect_metrics:
            self._collect_metrics(died, time_out)
```

`_get_dones()`와 `_reset_idx()` 사이에 다음 메서드를 추가한다.

```python
    def _collect_metrics(self, terminated, timeout):
        sensor = self.contact_sensors
        cols = self.metric_contact_ids
        contact = sensor.data.current_contact_time[:, cols] > 0
        last_air = sensor.data.last_air_time[:, cols]
        touchdown = sensor.compute_first_contact(
            self.step_dt, abs_tol=0.5 * self.physics_dt
        )[:, cols] & (last_air > 0)
        air = sensor.data.current_air_time[:, cols]
        stance = sensor.data.current_contact_time[:, cols]
        if self.cfg.num_agents > 1:
            delta = torch.cat([self.actions[k] - self.prev_actions[k]
                               for k in self.cfg.possible_agents], dim=-1)
        else:
            delta = self.actions - self.prev_actions

        # Store the terminal sample before the environment resets.
        values = {
            "velocity_error_sq": (self.vel_yaw[:, :2] - self.command_inputs_yaw[:, :2]).square().sum(-1),
            "heading_error_sq": wrap_to_pi(self.command_heading - self.root_heading).square().squeeze(-1),
            "tilt_sq": torch.acos((-self.projected_gravity[:, 2]).clamp(-1, 1)).square(),
            "contact": contact,
            "touchdown": touchdown,
            "last_air_time_s": last_air,
            "single_support_elapsed_s": torch.minimum(stance, air.flip((1,))).amax(dim=1),
            "ankle_speed": self._robot.data.body_link_lin_vel_w[:, self.metric_foot_ids, :2].norm(dim=-1),
            "action_delta_sq": delta.square().mean(dim=-1),
            "power_w": (self._robot.data.applied_torque * self.joint_vel).abs().sum(dim=-1),
            "speed_mps": self.root_lin_vel_w[:, :2].norm(dim=-1),
            "terminated": terminated,
            "timeout": timeout,
        }
        self.extras["metrics"] = {key: value.detach().clone() for key, value in values.items()}
```

### 3. `src/nominal_policy/main/play.py:20,95,253` — 유한한 checkpoint 평가 모드

`evaluate.py`라는 별도 agent loader를 만들 필요가 없다. 기존 `play.py`의 checkpoint/model 초기화 경로를 재사용한다. CLI parser에 추가한다.

```python
parser.add_argument("--eval-output", type=str, default=None)
parser.add_argument("--eval-command", type=float, nargs=2, default=None)
parser.add_argument("--eval-push", action="store_true")
```

`gym.make()` 전에 추가한다. 기본 play 실행과 평가 모드를 분리하고 scenario의 명령이 도중에 바뀌지 않도록 한다.

```python
    if args_cli.eval_output:
        if args_cli.task != "G1-gait" or args_cli.checkpoint is None or args_cli.seed is None:
            raise ValueError("Evaluation requires G1-gait, checkpoint and seed.")
        if args_cli.eval_command is None:
            raise ValueError("Evaluation requires a fixed command.")
        vx, vy = args_cli.eval_command
        env_cfg.collect_metrics = True
        env_cfg.commands.ranges.lin_vel_x = (vx, vx)
        env_cfg.commands.ranges.lin_vel_y = (vy, vy)
        env_cfg.commands.ranges.ang_vel_z = (0.0, 0.0)
        env_cfg.commands.resampling_time_range = (2 * env_cfg.episode_length_s,) * 2
        env_cfg.plotter = None
        env_cfg.viz_data = None
        if not args_cli.eval_push:
            env_cfg.events.push_robot = None
```

기존 plotter 초기화 직전(`:253`)에 다음 분기를 추가한다. 평가가 완료되면 기존의 무한 play loop에서 분리해 종료한다.

```python
    if args_cli.eval_output:
        from nominal_policy.reward_shaping.metrics import evaluate_checkpoint

        try:
            evaluate_checkpoint(agent, env, args_cli.eval_output, simulation_app)
        finally:
            env.close()
        return
```

### 4. `src/nominal_policy/reward_shaping/metrics.py` — 새 파일

첫 에피소드가 끝난 환경의 이후 데이터는 집계에서 제외한다. 환경별 Python 반복은 rollout 완료 후 CPU에서만 사용한다. TensorBoard 평균과 별개로 실제 episode별 데이터를 저장한다.

```python
import json
from pathlib import Path

import numpy as np
import torch


def summarize_episode(data, dt):
    contact = data["contact"].astype(bool)
    touchdown = data["touchdown"].astype(bool)
    duration = len(contact) * dt
    support = contact.sum(axis=1)
    events = touchdown[touchdown.any(axis=1)]
    sides = np.where(events.sum(axis=1) == 1, events.argmax(axis=1), -1)
    valid_pairs = (sides[1:] >= 0) & (sides[:-1] >= 0) if len(sides) else []
    alternations = ((sides[1:] != sides[:-1]) & valid_pairs).sum() if len(sides) > 1 else 0
    distance = data["speed_mps"].sum() * dt
    support_times = data["single_support_elapsed_s"][support == 1]
    ankle_speed = data["ankle_speed"][contact]

    def mean(values):
        return float(values.mean()) if len(values) else None

    def rms(squared_values):
        return float(np.sqrt(squared_values.mean())) if len(squared_values) else None

    row = {
        "failed": int(data["terminated"][-1]),
        "survival_s": duration,
        "velocity_rmse_mps": rms(data["velocity_error_sq"]),
        "heading_rmse_rad": rms(data["heading_error_sq"]),
        "tilt_rms_rad": rms(data["tilt_sq"]),
        "single_support_ratio": float((support == 1).mean()),
        "single_support_elapsed_p95_s": float(np.percentile(support_times, 95)) if len(support_times) else None,
        "double_flight_ratio": float((support == 0).mean()),
        "alternation_ratio": float(alternations / (len(sides) - 1)) if len(sides) > 1 else None,
        "stance_ankle_speed_rms_mps": rms(ankle_speed ** 2),
        "action_rate_rms_per_s": rms(data["action_delta_sq"][1:] / dt ** 2),
        "work_per_distance_jpm": float(data["power_w"].sum() * dt / distance) if distance > 0.01 else None,
    }
    for foot, name in enumerate(("left", "right")):
        swings = data["last_air_time_s"][:, foot][touchdown[:, foot]]
        row[f"{name}_touchdowns"] = len(swings)
        row[f"{name}_touchdown_hz"] = len(swings) / duration
        row[f"{name}_swing_s"] = mean(swings)
    return row


def evaluate_checkpoint(agent, env, output, simulation_app):
    agent.set_running_mode("eval")
    obs, _, infos = env.reset()
    dt = env._unwrapped.step_dt
    horizon = env._unwrapped.max_episode_length
    frames = []
    with torch.no_grad():
        for step in range(horizon):
            if not simulation_app.is_running():
                raise RuntimeError("Evaluation stopped before completion.")
            actions, _, _ = agent.act(obs, infos, timestep=step, deterministic=True)
            obs, _, _, _, _, infos = env.step(actions)
            frames.append(infos["metrics"])

    data = {key: torch.stack([frame[key] for frame in frames]).cpu().numpy()
            for key in frames[0]}
    done = data["terminated"] | data["timeout"]
    if not done.any(axis=0).all():
        raise RuntimeError("Some first episodes did not finish.")
    episodes = [summarize_episode({key: value[:end + 1, i] for key, value in data.items()}, dt)
                for i, end in enumerate(done.argmax(axis=0))]
    summary = {}
    for key in episodes[0]:
        values = [row[key] for row in episodes if row[key] is not None]
        if any(not np.isfinite(value) for value in values):
            raise RuntimeError(f"Non-finite evaluation metric: {key}")
        summary[key] = {"mean": float(np.mean(values)) if values else None,
                        "p95": float(np.percentile(values, 95)) if values else None,
                        "count": len(values)}
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps({"episodes": episodes, "summary": summary},
                               indent=2, allow_nan=False))
    temp.replace(path)
```

`summary.failed.mean`이 failure rate다. `single_support_elapsed_p95_s`는 제어 스텝에서 관측한 연속 지지 시간의 p95다. 완성된 단일 지지 구간의 시간 분포는 접촉 전환 검증 후 추가한다. `action_rate`는 초기 action transition을 제외한다. 필요하면 위 평가 결과로 phase plotter와 동일한 추가 그래프를 생성할 수 있다.

### 5. `src/nominal_policy/main/train.py:31,86,95,130,272,431,464` — 재현 가능한 실험 인터페이스

기존 train entry point를 유지하며 `--reward-config`, `--train-steps`, `--output-dir`을 추가한다. 새로운 reward-config 파일은 승인된 key/range의 설정값만 포함하고, 파라미터 변경이 소스 코드에 누적되지 않게 한다.

```python
parser.add_argument("--reward-config", type=str, default=None)
parser.add_argument("--train-steps", type=int, default=None)
parser.add_argument("--output-dir", type=str, default=None)
```

`main()`의 cfg를 로드한 직후(`:86`)에 다음을 추가한다. `json`, `math`, `Path` import를 파일 상단에 추가한다. 아래 범위는 초기 실험 예시이며 사용자가 승인한 범위로 확정한다.

```python
    if args_cli.reward_config:
        if args_cli.task != "G1-gait":
            raise ValueError("Reward overrides are currently defined for G1-gait.")
        bounds = {
            "w_single_contact": (0.0, 8.0), "w_feet_air_time": (0.0, 8.0),
            "single_contact_window": (0.1, 0.5), "air_time_threshold": (0.1, 0.6),
            "w_action_rate": (0.0, 0.2), "w_track_lin_vel": (2.5, 10.0),
        }
        overrides = json.loads(Path(args_cli.reward_config).read_text())
        for key, value in overrides.items():
            if key not in bounds or type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Invalid reward override: {key}")
            if not bounds[key][0] <= value <= bounds[key][1]:
                raise ValueError(f"Reward override out of range: {key}")
            setattr(env_cfg, key, float(value))
    if args_cli.train_steps is not None:
        if args_cli.train_steps <= 0 or args_cli.train_steps % cfg["agent"]["rollouts"]:
            raise ValueError("Train steps must be a positive multiple of rollout length.")
        cfg["train"]["timesteps"] = args_cli.train_steps
```

`log_dir`을 정한 뒤(`:95`), 실행 경로를 명시하고 기존 실행 결과와 충돌하지 않게 한다.

```python
    if args_cli.output_dir:
        log_dir = os.path.abspath(args_cli.output_dir)
        os.makedirs(log_dir, exist_ok=False)
        reward_keys = [name for name in dir(env_cfg) if name.startswith("w_")]
        reward_keys += ["single_contact_window", "air_time_threshold"]
        params = {name: getattr(env_cfg, name) for name in reward_keys if hasattr(env_cfg, name)}
        Path(log_dir, "reward_config.json").write_text(json.dumps(params, indent=2))
```

짧은 smoke test에서도 interval이 0이 되지 않도록 기존 `:130–133`을 교체한다.

```python
    write_interval = cfg["agent"]["experiment"]["write_interval"]
    checkpoint_interval = cfg["agent"]["experiment"]["checkpoint_interval"]
    if write_interval == "auto":
        write_interval = max(1, cfg["train"]["timesteps"] // 100)
    if checkpoint_interval == "auto":
        checkpoint_interval = max(1, cfg["train"]["timesteps"] // 5)
```

`:272`의 loop 종료 조건을 정확한 timestep에 맞춘다.

```python
    while simulation_app.is_running() and timestep < cfg["train"]["timesteps"]:
```

`:432`에서 마지막 스텝의 체크포인트를 반드시 저장하도록 한다.

```python
        if timestep % checkpoint_interval == 0 or timestep == cfg["train"]["timesteps"]:
```

`:367`에서 마지막 스텝 로그도 저장하고 `:465`의 `env.close()` 직전에 writer를 flush/close한다. 시뮬레이터가 도중에 종료되면 성공 종료와 구별한다.

```python
        if timestep % write_interval == 0 or timestep == cfg["train"]["timesteps"]:
```

```python
    writer.flush()
    writer.close()
    env.close()
    if timestep != cfg["train"]["timesteps"]:
        raise RuntimeError("Training stopped before the requested timestep.")
```

### 6. `src/nominal_policy/reward_shaping/runner.py` — 새 파일

한 trial을 결정된 설정으로 실행하는 함수다. Codex는 이 함수를 호출하고 기존 `AISL-RL/src/lib/utils/tensorboard_utils.py:42`를 사용해 학습 scalar를 읽는다. Agent의 사고와 원인 분석은 Codex/Claude 세션에서 수행한다.

```python
import json
import subprocess
import sys
from pathlib import Path


def run_trial(root, trial_dir, proposal, protocol):
    root = Path(root).resolve()
    trial_dir = Path(trial_dir).resolve()
    trial_dir.mkdir(parents=True, exist_ok=False)
    proposal_path = trial_dir / "proposal.json"
    proposal_path.write_text(json.dumps(proposal, indent=2))
    reward_path = trial_dir / "reward_overrides.json"
    reward_path.write_text(json.dumps(proposal["overrides"], indent=2))
    main = root / "src/nominal_policy/main"
    common = ["--task", "G1-gait", "--algorithm", "MAPPO", "--model", "Shared"]
    train_dir = trial_dir / "train"
    steps = protocol["train_steps"]

    def run(args, log):
        with log.open("w") as stream:
            subprocess.run([sys.executable, *map(str, args)], cwd=root,
                           stdout=stream, stderr=subprocess.STDOUT, check=True)

    run([main / "train.py", *common, "--seed", protocol["train_seed"],
         "--num_envs", protocol["train_envs"], "--train-steps", steps,
         "--reward-config", reward_path, "--output-dir", train_dir], trial_dir / "train.log")
    checkpoint = train_dir / f"agent_{steps}.pt"
    if not checkpoint.is_file():
        raise RuntimeError(f"Missing checkpoint: {checkpoint}")

    eval_dir = trial_dir / "eval"
    eval_dir.mkdir()
    reports = []
    for scenario in protocol["scenarios"]:
        for seed in protocol["eval_seeds"]:
            name = f"{scenario['name']}_{seed}"
            output = eval_dir / f"{name}.json"
            args = [main / "play.py", *common, "--checkpoint", checkpoint,
                    "--seed", seed, "--num_envs", protocol["eval_envs"],
                    "--eval-output", output, "--eval-command", *scenario["command"]]
            if scenario["push"]:
                args.append("--eval-push")
            run(args, eval_dir / f"{name}.log")
            reports.append({"scenario": scenario["name"], "seed": seed,
                            "report": json.loads(output.read_text())})
    (trial_dir / "results.json").write_text(json.dumps(reports, indent=2, allow_nan=False))
    return checkpoint, reports
```

Runner가 개별 trial 실행을 담당하면 Codex는 다음 반복을 수행한다. 모든 trial의 종료 상태, 전체 GPU/시간 예산, 동일 protocol 여부 및 후보 채택 조건을 확인한다. `results.json`이 완성된 trial만 분석 대상으로 사용한다. 자동 최적화 단계에서 사용하는 예산/재시작 상태 관리 및 `best.json` 갱신은 평가 모듈을 검증한 후 확정한다.

실험 가설 파일 예시 (`proposal.json`). 아래 설정은 데이터 구조 설명을 위한 예시이다.

```json
{
  "hypothesis": "Reduce prolonged single-foot support and improve alternating touchdown.",
  "target_metric": "alternation_ratio",
  "overrides": {"w_single_contact": 3.0}
}
```

### 7. 검증 및 구현 순서

1. Codex는 평가기와 train CLI의 설계를 확정하고, Claude Code에는 평가 지표 데이터 경로 및 계산 정의 분석을 요청한다. `consult.md` 승인 후 별도 파일의 평가기 작성 등 제한된 작업을 맡긴다. 현재 source 변경은 승인 대기 상태다.
2. 설치된 Isaac Lab 및 AISL-RL import 확인, syntax check, synthetic contact sequence와 조기 종료 episode 집계 확인.
3. 기존 checkpoint를 이용하여 2–8개 환경에서 동일 seed의 평가를 두 번 실행한다. 리셋 직전 데이터, 좌우 발 순서, 단위, 유효 event 수 및 JSON 값을 검증한다.
4. 승인받은 소규모 train budget으로 정확한 최종 checkpoint 저장과 TensorBoard 종료 로그를 확인한다.
5. Baseline 평가 결과를 함께 검토하여 metric 목표, 허용 오차와 GPU 예산을 확정한 뒤 자동 반복 실험을 시작한다.

이 문서는 설계 및 제안 코드를 담고 있다. 실제 simulator 실행, 학습 및 지표 계산 검증은 아직 수행하지 않았다.
