# G1-gait Automatic RL — 구현 및 동작 검증

## Conclusion

사용자가 승인한 Automatic RL 구조를 SPINAL에 적용했다. Codex와 Claude는 동일한 원자료를 독립적으로 분석한 뒤 서로의 reward shaping 가설을 비판하고 기존 reward weight만 조절한다. Train, play, 분석·review, 결과 저장을 별도의 trial에서 반복한다.

- 기본 n=6은 성공적으로 종료되고 산출물 검증까지 통과한 학습 횟수이며 baseline을 포함한다.
- 실패/중단 attempt는 n에 포함하지 않는다. 첫 학습 오류 이후에는 같은 후보를 새 trial 디렉터리에서 자율 재시도한다.
- 2회 연속 학습 오류가 발생하면 ARL을 종료하고 repository의 consult.md를 디버깅용으로 새로 작성하여 사용자와 원인 및 수정 방향을 검토한다. 성공이나 중단은 연속 오류 횟수를 초기화한다.
- 사용자 명시적 중단/feedback은 즉시 다음 학습을 정지하고 현재 process를 정리한다. 수정된 protocol과 metric, shaping 방식을 기록한 뒤 user 지시에 따라 재개한다.
- 마지막 성공 학습의 평가, adversarial review, 지정된 추가 seed 평가 및 종합 보고서까지 마치면 await 상태로 종료한다.
- 새로운 함수/메서드에 영어 핵심 docstring을 작성했다. Claude에게 G1 평가 adapter와 play entry point의 소스 분석 및 작성을 분담하고 Codex가 실제 시뮬레이션과 통합 검증을 수행했다.

현재 검증 단계에서 연구용 reward weight는 변경하지 않았다. 기본 4096환경 × 63,984 step의 장기 학습은 사용자의 ARL 시작 지시에 따라 진행한다.

## Logic

### ARL 초기 protocol

`src/nominal_policy/envs/G1/G1_gait/cfg/arl_protocol.json`에 기본값을 저장했다. MAPPO Shared, train seed 42, 4096 env, 63,984 control step, evaluation seed 101, 4 env × 6 episode, 최종 confirmation seed 201 및 301이다. 기본 G1 episode는 10초, physics step 0.005초, control step 0.02초다. n은 시작 시 변경할 수 있다.

| Wave | Env 0 | Env 1 | Env 2 | Env 3 |
| --- | --- | --- | --- | --- |
| 0 | Stand | Slow | Normal | Fast |
| 1 | Forward-left | Forward-right | Stand → walk | Walk → stand |
| 2 | Stand + forward push | Normal + lateral push | Fast + backward push | Slow + roll push |
| 3 | Normal | Fast | Forward-left | Forward-right |
| 4 | Stand + lateral push | Normal + combined push | Start/stop + pitch push | Diagonal + lateral push |
| 5 | Slow + backward push | Fast + lateral push | Walk → stand + push | Stand → walk + push |

Slow/normal/fast의 기본 속도는 0.4/0.8/1.2 m/s, diagonal은 (0.8, ±0.5) m/s이다. 각 wave의 실제 command와 push 시간 및 크기는 manifest에 기록한다. 처음 종료된 episode만 계산하고 다음 자동 reset episode는 평가에서 제외한다. Stand와 moving metric은 분리한다. 기존 training reward와 domain randomization을 유지하며, evaluation에서만 schedule을 적용한다.

| Metric | 측정 |
| --- | --- |
| Train | raw/weighted rewards, episode length, policy/value/entropy loss, KL, learning rate, 물리 metric |
| Safety / tracking | failure, survival, velocity/heading RMSE, tilt RMS/p95, root height, vertical velocity |
| Gait / contact | cadence, stance/swing, alternation, 비대칭, single/double support, flight, stance ankle speed |
| Standing | drift, speed RMS, touchdown, support |
| Smoothness / effort | action rate RMS, absolute mechanical work per distance |
| Recovery | 계획 event 성공률, event 실행률, 실제 실행 event의 조건부 recovery rate, 회복 시간 및 peak error/tilt |

Gait score는 moving segment에만 적용하며 alternation 0.50, 좌우 cadence balance 0.25, min cadence의 1 Hz 정규화 값 0.25를 사용한다. 초기 recovery gate는 velocity error ≤0.2 m/s, tilt ≤0.2 rad를 0.5초 유지하는 시점이며 protocol에서 수정할 수 있다. 사용자 피드백은 version이 붙은 protocol로 관리하고 필요한 경우 원시 trajectory 재집계 또는 checkpoint 재평가를 통해 비교한다.

### 진행 상태와 중단

```mermaid
flowchart TD
    A[Prepare protocol and trial] --> B[Train]
    B --> C{Verified success?}
    C -->|Yes| D[Increment successful count]
    C -->|First error| E[New attempt with same weights]
    E --> B
    C -->|Two consecutive errors| F[Rewrite debugging consult and stop]
    C -->|Interruption| G[Preserve partial artifacts]
    G --> H[Resume on user direction if user interrupted]
    D --> I[Play ARL]
    I --> J[Codex and Claude independent review]
    J --> K[Cross critique and resolution]
    K --> L{Successful count reaches n?}
    L -->|No| A
    L -->|Yes| M[Confirmation evaluation and final report]
    M --> N[Awaiting user feedback]
```

Supervisor는 외부 subprocess를 실행하고 stdout/stderr를 파일에 저장한다. Herdr 관리 pane에서 실행할 때는 별도 shell pane을 우선 사용한다. 현재 작업 세션에서는 HERDR_ENV가 설정되지 않아 별도 shell subprocess를 사용했다. Child는 1초마다 확인하고 상태 JSON은 약 30초마다 저장한다. Codex는 약 60초 간격으로 작은 JSON을 읽으며 10분 heartbeat 정체 시 log tail, GPU 및 process 상태로 원인을 확인한다. 성공은 정상 종료 코드, 목표 step/episode, checkpoint, 유효한 metric CSV/plot 및 실제 영상이 모두 충족되어야 한다.

User STOP 발생 시 자율적 후속 학습을 정지한다. Child에게 별도 stop sentinel을 전달하고 rollout/step 경계 cleanup을 기다린다. 필요할 경우 owned process group에만 SIGTERM/SIGKILL을 전달한다. 명시적 사용자 중단은 사용자 지시 이후 재개하고 복구 가능한 비사용자 중단/첫 실패는 다음 attempt에서 다시 실행한다. 두 연속 실패 시 debug consult를 생성하고 추가 실행을 금지한다.

각 agent는 학습 대기 중 context 사용량이 50% 이상이면 experiment 및 review 상태를 저장한 후 interactive session의 /compact를 수행한다. 현재 Claude CLI non-interactive 검토에서는 직접 slash command를 사용할 수 없으므로 영속 파일을 통해 세션 간 작업 상태를 전달했다.

### 산출물

```text
logs/ARL/G1-gait/<experiment>/
    protocol.json, protocols/, feedback.md, status.json, REPORT.md
    source_snapshot/, comparison.csv, comparison_v<version>.png, best.json
    trial_000/
        proposal.json, weights.json, weight_overrides.json
        train/{train.log, progress.json, stage_status.json, agent_<step>.pt,
               events.out.tfevents.*, metrics.csv, plots/, videos/}
        play/{play.log, progress.json, stage_status.json, scenario_manifest.json,
              trajectory.csv, episodes.csv, segments.csv, recovery.csv,
              summary.csv, summary.json, plots/, videos/, waves/}
        review/{codex_analysis.md, claude_analysis.md, codex_critique.md,
                claude_critique.md, resolution.md}
        analysis.md, decision.json
        confirmation/seed_<seed>/
```

Actual successful trial 수는 stage_status에서 재구성한다. 실패한 play/confirmation 재시도는 기존 stage를 timestamp가 붙은 별도 경로에 보존한다. Review file 및 decision을 검사하기 전에는 다음 train을 시작할 수 없다. Code는 소유한 stage를 file lock으로 직렬화하고 동일 경로 중복 실행을 막는다.

## Code

아래는 적용된 source의 핵심 코드이다. 각 링크의 실제 파일에는 전체 구현과 함수별 영어 설명이 있다.


### G1 config

[src/nominal_policy/envs/G1/G1_gait/G1_gait_env_cfg.py:13](src/nominal_policy/envs/G1/G1_gait/G1_gait_env_cfg.py#L13)

ARL을 사용하는 경우에만 pre-reset metric 수집을 켠다.

```python

# Training Environment
@configclass
class G1GaitEnvCfg(G1BaseEnvCfg):
    ## ==================== Environment parameters ==================== ##
    episode_length_s = 10.0
    sim_dt = 1/200
    decimation = 4
    observation_history_length: int = 5  # Number of policy observations, including the current step.
    state_history_length: int = 5  # Number of critic states, including the current step.
```


### G1 train/play 공통 metric

[src/nominal_policy/envs/G1/G1_gait/G1_gait_env.py:470](src/nominal_policy/envs/G1/G1_gait/G1_gait_env.py#L470)

종료 상태와 접촉, raw command, 속도, 자세, 동작 및 effort를 reset 이전 상태에서 clone한다. 기존 reward 수식은 유지하며 raw height/termination 항목을 기록한다.

```python
    def _collect_arl_metrics(self, terminated, timeout):
        """Capture pre-reset physical metrics and terminal flags for train and play."""
        sensor = self.contact_sensors
        cols = self.arl_contact_ids
        data = sensor.data
        stance = data.current_contact_time[:, cols]
        air = data.current_air_time[:, cols]
        last_air = data.last_air_time[:, cols]
        last_stance = data.last_contact_time[:, cols]
        tol = 0.5 * self.physics_dt
        touchdown = sensor.compute_first_contact(self.step_dt, abs_tol=tol)[:, cols] & (last_air > 0)
        liftoff = sensor.compute_first_air(self.step_dt, abs_tol=tol)[:, cols] & (last_stance > 0)
        arm_delta = self.actions["arm"] - self.prev_actions["arm"]
        leg_delta = self.actions["leg"] - self.prev_actions["leg"]
        values = {
            "command_world_xy": self.command_inputs_w[:, :2],
            "vertical_velocity_mps": self.root_lin_vel_w[:, 2],
            "command_xy": self.command_inputs_yaw[:, :2],
            "velocity_xy": self.vel_yaw[:, :2],
            "heading_rad": wrap_to_pi(self.command_heading - self.root_heading).squeeze(-1),
            "tilt_rad": torch.acos((-self.projected_gravity[:, 2]).clamp(-1, 1)),
            "root_height_m": self.root_pos_w[:, 2],
            "root_pos_w": self.root_pos_w,
            "contact": stance > 0,
            "touchdown": touchdown,
            "liftoff": liftoff,
            "last_air_s": last_air,
            "last_stance_s": last_stance,
            "single_support_s": torch.minimum(stance, air.flip((1,))).amax(dim=1),
            "ankle_speed_mps": self._robot.data.body_link_lin_vel_w[:, self.arl_foot_ids, :2].norm(dim=-1),
            "arm_action_rate_sq": arm_delta.square().mean(-1) / self.step_dt ** 2,
            "leg_action_rate_sq": leg_delta.square().mean(-1) / self.step_dt ** 2,
            "power_w": (self._robot.data.applied_torque * self.joint_vel).abs().sum(-1),
            "speed_mps": self.root_lin_vel_w[:, :2].norm(dim=-1),
            "terminated": terminated,
            "timeout": timeout,
        }
        self.extras["arl_metrics"] = {key: value.detach().clone()
                                      for key, value in values.items()}
```


### Train weight 적용

[src/nominal_policy/main/train.py:97](src/nominal_policy/main/train.py#L97)

기존 w_* field의 값만 JSON으로 받아 적용한다. 목표 step 및 전체 weight snapshot을 저장한다.

```python

    if args_cli.arl_weights is not None:
        if args_cli.task != "G1-gait" or algorithm != "mappo" or model != "shared":
            raise ValueError("ARL currently supports G1-gait MAPPO Shared.")
        weights = json.loads(Path(args_cli.arl_weights).read_text())
        if not isinstance(weights, dict):
            raise ValueError("Reward weights must be a JSON object.")
        for key, value in weights.items():
            if not key.startswith("w_") or not hasattr(env_cfg, key):
                raise ValueError(f"Unknown reward weight: {key}")
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid reward weight: {key}")
            setattr(env_cfg, key, float(value))
        env_cfg.collect_arl_metrics = True
    if args_cli.train_steps is not None:
        steps = args_cli.train_steps
        if steps <= 0 or steps % cfg["agent"]["rollouts"]:
            raise ValueError("Train steps must be a positive multiple of rollouts.")
        cfg["train"]["timesteps"] = steps

    # specify directory for logging experiments (load checkpoint)
    log_root_path = os.path.join("logs", cfg["agent"]["experiment"]["directory"])
    log_root_path = os.path.abspath(log_root_path)
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_{algorithm}"
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    print(f"[INFO] Exact experiment name requested from command line: {log_dir}")
    if cfg["agent"]["experiment"]["experiment_name"]:
        log_dir += f"_{cfg['agent']['experiment']['experiment_name']}"
    log_dir = os.path.join(log_root_path, log_dir)
    if args_cli.output_dir is not None:
        log_dir = os.path.abspath(args_cli.output_dir)
        Path(log_dir).mkdir(parents=True, exist_ok=True)
    if args_cli.arl_weights is not None:
        actual_weights = {name: getattr(env_cfg, name) for name in dir(env_cfg)
                          if name.startswith("w_")}
        Path(log_dir, "weights.json").write_text(json.dumps(actual_weights, indent=2))
        publish_progress(log_dir, "initializing", step=0, total_steps=cfg["train"]["timesteps"])
        if args_cli.video:
            env_cfg.viewer = ViewerCfg(origin_type="asset_root", asset_name="robot",
                                       env_index=0, eye=(0.0, 3.0, 0.5),
                                       lookat=(0.0, 0.0, 0.0))
```


### Train 종료와 cleanup

[src/nominal_policy/main/train.py:575](src/nominal_policy/main/train.py#L575)

Rollout boundary의 stop 감지, writer/video 종료, 실패/중단 marker 및 정확한 완료 step 검증을 적용한다.

```python
            states = next_states
            infos = next_infos
            if arl and timestep % buffer.buffer_size == 0 and stop_requested():
                raise InterruptedError("ARL stop requested.")

    except (InterruptedError, KeyboardInterrupt):
        if arl:
            publish_progress(log_dir, "stopped", step=timestep, total_steps=target,
                             elapsed_s=time.monotonic() - started)
        raise
    except Exception as error:
        if arl:
            publish_progress(log_dir, "failed", step=timestep, total_steps=target,
                             error=repr(error), elapsed_s=time.monotonic() - started)
        raise
    finally:
        writer.flush()
        writer.close()
        env.close()

    # After the loop and its cleanup have completed.
    if arl:
        if timestep != target:
            raise RuntimeError("Training stopped before the requested timestep.")
        publish_progress(log_dir, "finished", step=timestep, total_steps=target,
                         elapsed_s=time.monotonic() - started)


if __name__ == "__main__":
    try:
```


### 평가 command schedule

[src/nominal_policy/arl/g1_gait.py:121](src/nominal_policy/arl/g1_gait.py#L121)

기존 commander와 history를 사용하고 reset 및 commander update 후 예정 command를 넣는다.

```python
    def _get_observations(self):
        """Apply the scheduled command before the policy observation history is updated.

        Runs after reset and commander.update() in both reset() and step(), so it overrides
        any random resample. The next _get_dones() copies the same command into the metrics.
        """
        if self.arl_commands is not None:
            cmd = self.arl_commands[self.arl_env_ids, self._schedule_index()]
            self.commands.vel_command_w.copy_(cmd)
            self.commands.is_standing_env.copy_(cmd[:, :2].norm(dim=-1) < 1e-6)
            self.command_inputs_b.copy_(self.commands.command_b)
            self.command_inputs_yaw.copy_(self.commands.command_yaw)
            self.command_inputs_w.copy_(self.commands.command_w)
            self.command_heading.copy_(self.commands.heading)
        return super()._get_observations()
```


### Push disturbance 적용

[src/nominal_policy/arl/g1_gait.py:137](src/nominal_policy/arl/g1_gait.py#L137)

Body-frame delta를 world-frame으로 회전하여 실제 root velocity에 더하고 적용 내역을 수집한다.

```python
    def _pre_physics_step(self, actions):
        """Apply each scheduled body-frame push once, before the decimated physics loop.

        Matches randomizer.push_by_setting_velocity: body-frame delta rotated to world frame.
        """
        if self.arl_commands is not None:
            delta_b = self.arl_pushes[self.arl_env_ids, self._schedule_index()]
            ids = (self.arl_active & delta_b.ne(0).any(dim=-1)).nonzero().flatten()
            self.arl_push_delta_w.zero_()
            if ids.numel():
                quat = self._robot.data.root_quat_w[ids]
                delta_w = torch.cat([quat_apply(quat, delta_b[ids, :3]),
                                     quat_apply(quat, delta_b[ids, 3:])], dim=-1)
                velocity = self._robot.data.root_vel_w[ids] + delta_w
                self._robot.write_root_velocity_to_sim(velocity, env_ids=ids)
                self.arl_push_delta_w[ids] = delta_w
        super()._pre_physics_step(actions)
```


### 4환경 mosaic video

[src/nominal_policy/arl/g1_gait.py:163](src/nominal_policy/arl/g1_gait.py#L163)

동일 physics step의 네 환경을 2×2 영상으로 기록한다. 2회 render로 stale view를 피하며 eval env spacing을 20 m로 설정했다. close에서 asset tracking을 해제한다.

```python
    def render(self, recompute=False):
        """Render a synchronized 2x2 mosaic: env0 top-left, env1 top-right, env2/env3 bottom."""
        if self.render_mode != "rgb_array" or self.viewport_camera_controller is None:
            return super().render(recompute)
        if self.num_envs != 4:
            raise RuntimeError("Mosaic rendering expects exactly four environments.")
        controller = self.viewport_camera_controller
        # Create the RGB annotator before reading any view.
        if not hasattr(self, "_rgb_annotator"):
            super().render(recompute=False)
        frames = []
        try:
            for env_id in range(self.num_envs):
                controller.set_view_env_index(env_id)
                controller.update_view_to_asset_root(controller.cfg.asset_name or "robot")
                for _ in range(self.arl_render_passes):
                    self.sim.render()
                frames.append(np.array(super().render(recompute=True), copy=True))
        finally:
            controller.set_view_env_index(0)
        return np.concatenate([np.concatenate(frames[:2], axis=1),
                               np.concatenate(frames[2:], axis=1)], axis=0)
```


### 독립 Play ARL

[src/nominal_policy/main/play_arl.py:94](src/nominal_policy/main/play_arl.py#L94)

MAPPO checkpoint를 optimizer 없이 deterministic inference로 실행한다. 평가 전용 config와 wave별 seed를 사용하고 첫 episode를 한 번씩 평가한다.

```python
def build_env_cfg(cfg):
    """Use the training env config, but remove random pushes/yaw and track one robot per view."""
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env_cfg.seed = args.seed
    cfg["agent"]["seed"] = args.seed
    env_cfg.total_timesteps = cfg["train"]["timesteps"]
    env_cfg.collect_arl_metrics = True
    # Separate evaluation robots so camera views do not include neighboring robots.
    env_cfg.scene.env_spacing = 20.0
    # Disturbances come only from the scheduled pushes.
    env_cfg.events.push_robot = None
    # Fixed initial yaw makes world-frame commands and pushes comparable across candidates.
    env_cfg.events.reset_base.params["pose_range"]["yaw"] = (0.0, 0.0)
    # Commands are overwritten every step; a long resampling time just avoids needless resamples.
    env_cfg.commands.resampling_time_range = (20.0, 20.0)
    env_cfg.plotter = None
    env_cfg.viz_data = None
    # Even tile size keeps the 2x2 mosaic H.264 friendly (960x540).
    env_cfg.viewer = ViewerCfg(origin_type="asset_root", asset_name="robot",
                               env_index=0, eye=(0.0, 3.0, 0.7), lookat=(0.0, 0.0, 0.0),
                               resolution=(480, 270))
    return env_cfg
```


### Recovery 평가

[src/nominal_policy/arl/metrics.py:240](src/nominal_policy/arl/metrics.py#L240)

실행 여부와 성공 여부를 구분한다. 사용자 feedback으로 recovery criterion을 protocol에서 수정할 수 있다.

```python
def summarize_recovery(data, dt, identity, scenario, criteria=None):
    """Measure transition and push recovery within their planned event windows."""
    speed_error = np.linalg.norm(data["velocity_xy"] - data["command_xy"], axis=1)
    criteria = criteria or {"velocity_error_mps": 0.2, "tilt_rad": 0.2, "hold_s": 0.5}
    good = ((speed_error <= criteria["velocity_error_mps"])
            & (data["tilt_rad"] <= criteria["tilt_rad"]))
    hold = max(1, round(criteria["hold_s"] / dt))
    planned = [("transition", round(t / dt)) for t, _, _ in scenario["commands"][1:]]
    planned.extend(("push", round(t / dt)) for t, _ in scenario["pushes"])
    planned.sort(key=lambda event: event[1])
    rows = []
    for i, (kind, start) in enumerate(planned):
        later = [step for _, step in planned[i + 1:] if step > start]
        end = min(len(good), min(later) if later else len(good))
        executed = start < len(good)
        if kind == "push" and executed:
            executed = bool(np.any(data["push_delta_w"][start]))
        success = False
        recovery = None
        peak_error = peak_tilt = None
        if executed and end > start:
            window = good[start:end]
            if len(window) >= hold:
                matches = np.flatnonzero(np.convolve(
                    window.astype(int), np.ones(hold, dtype=int), mode="valid") == hold)
                if len(matches):
                    success = True
                    recovery = float((matches[0] + hold) * dt)
            peak_error = float(speed_error[start:end].max())
            peak_tilt = float(data["tilt_rad"][start:end].max())
        rows.append({**identity, "event": kind, "event_s": start * dt,
                     "executed": executed, "recovered": success if executed else None,
                     "planned_success": success,
                     "recovery_s": recovery, "peak_error_mps": peak_error,
                     "peak_tilt_rad": peak_tilt})
    return rows
```


### CSV 및 metric 재집계

[src/nominal_policy/arl/metrics.py:278](src/nominal_policy/arl/metrics.py#L278)

조건부 recovery의 분모는 실행된 이벤트 수이며 미실행 이벤트의 conditional 값은 null이다. 계획 성공률, 실행률, n_planned/n_executed를 함께 집계한다. 나머지 함수는 trajectory, episode, segment 및 plot을 생성한다.

```python
def write_play_summary(output):
    """Combine completed wave tables and aggregate scenario-specific metrics."""
    parts = {}
    for name in ("trajectory", "episodes", "segments", "recovery"):
        files = sorted(output.glob(f"waves/*/{name}.csv"))
        if files:
            parts[name] = pd.concat([pd.read_csv(file) for file in files], ignore_index=True)
            if name == "recovery":
                for column in ("executed", "recovered"):
                    parts[name][column] = parts[name][column].astype("boolean")
                # Keep planned-event success and conditional recovery denominators distinct.
                parts[name]["recovered"] = parts[name]["recovered"].where(parts[name]["executed"])
                parts[name]["planned_success"] = parts[name]["recovered"].fillna(False)
            parts[name].to_csv(output / f"{name}.csv", index=False)

    rows = []
    for table, keys in (
        ("episodes", ["scenario"]),
        ("segments", ["scenario", "mode"]),
        ("recovery", ["scenario", "event"]),
    ):
        frame = parts.get(table)
        if frame is None or frame.empty:
            continue
        for group, part in frame.groupby(keys, sort=True):
            identity = dict(zip(keys, group if isinstance(group, tuple) else (group,)))
            excluded = {"env_id", "wave_id", "seed", "start_s", "end_s", "event_s",
                        "command_vx", "command_vy"}
            columns = part.select_dtypes(include=["number", "bool"]).columns
            for metric in columns:
                if metric in excluded:
                    continue
                values = part[metric].dropna().to_numpy(dtype=float)
                event_counts = ({"n_planned": len(part), "n_executed": int(part["executed"].sum())}
                                if table == "recovery" else {})
                metric_name = {"executed": "event_execution_rate",
                               "planned_success": "planned_success_rate",
                               "recovered": "conditional_recovery_rate"}.get(metric, metric)
                rows.append({"table": table, **identity, **event_counts, "metric": metric_name,
                             "mean": float(values.mean()) if len(values) else None,
                             "p95": float(np.percentile(values, 95)) if len(values) else None,
                             "count": len(values)})
    df = pd.DataFrame(rows)
    df.to_csv(output / "summary.csv", index=False)
    (output / "summary.json").write_text(df.to_json(orient="records", indent=2))
```


### Train artifact export

[src/nominal_policy/arl/artifacts.py:10](src/nominal_policy/arl/artifacts.py#L10)

기존 AISL-RL TensorBoard utility를 재사용하여 CSV와 plot을 생성하고 verify_videos에서 ffprobe로 실제 mp4를 검증한다.

```python
def export_train_metrics(root, train_dir):
    """Convert the recorded TensorBoard scalars into CSV and grouped plots."""
    train_dir = Path(train_dir)
    script = Path(root) / "AISL-RL/src/lib/utils/tensorboard_utils.py"
    spec = importlib.util.spec_from_file_location("arl_tensorboard_utils", script)
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    files = utils.find_event_files(train_dir)
    if not files:
        raise RuntimeError("Training exported no TensorBoard events.")
    df = utils.read_scalars_from_event_files(files, only_common_tags=False)
    if df.empty:
        raise RuntimeError("Training exported no scalar metrics.")
    df.to_csv(train_dir / "metrics.csv", index=False)
    utils.plot_prefix_statistics(
        {"train": files}, train_dir / "plots",
        prefixes=["Episode", "Reward", "Task Reward", "Task Penalty",
                  "Diagnostics", "Weighted", "Optimization", "Physical"],
        only_common_tags=False, show=False,
    )
```


### Atomic progress 및 상태 파일

[src/nominal_policy/arl/progress.py:7](src/nominal_policy/arl/progress.py#L7)

JSON을 atomic replace하여 monitoring 중 부분 파일 읽기를 방지한다. publish_progress와 stop_requested가 simulator 및 supervisor에서 공유된다.

```python
def write_json(path, data):
    """Publish a complete JSON snapshot atomically on the same filesystem."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
    os.replace(temporary, path)
```


### 학습/평가 subprocess supervision

[src/nominal_policy/arl/runner.py:37](src/nominal_policy/arl/runner.py#L37)

Child PID, exit code, timed heartbeat, timeout, stop을 감시한다. train_trial과 play_trial에서 실제 artifact까지 검증한다.

```python
def run_command(root, script, arguments, directory, stop_file, timeout, status):
    """Supervise a simulator child and return only after confirmed process exit."""
    if timeout <= 0:
        raise TimeoutError("ARL time budget exhausted.")
    if stop_file.exists():
        raise InterruptedError("ARL stop requested before launch.")
    command = [sys.executable, "-u", str(root / script), *map(str, arguments)]
    sentinel = directory / "STOP_CHILD"
    env = {**os.environ, "ARL_STOP_FILE": str(sentinel)}
    started = time.monotonic()
    status_path = directory / "stage_status.json"
    log = directory / f"{status['stage']}.log"
    status.update(command=command, log=str(log), state="starting")
    write_json(status_path, status)
    with log.open("x") as stream:
        process = subprocess.Popen(command, cwd=root, env=env, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        status.update(child_pid=process.pid, state="running")
        write_json(status_path, status)
        last_report = 0.0
        try:
            while process.poll() is None:
                elapsed = time.monotonic() - started
                if stop_file.exists():
                    status.update(state="stopping", reason="user_interrupt")
                    write_json(status_path, status)
                    status["exit_code"] = stop_child(process, sentinel)
                    raise InterruptedError("ARL stop requested.")
                if elapsed >= timeout:
                    status.update(state="stopping", reason="time_budget")
                    write_json(status_path, status)
                    status["exit_code"] = stop_child(process, sentinel)
                    raise TimeoutError("ARL stage time budget exhausted.")
                if elapsed - last_report >= 30:
                    progress = read_json(directory / "progress.json")
                    age = time.time() - progress.get("updated_at", status["started_at"])
                    status.update(elapsed_s=elapsed, progress=progress, heartbeat_age_s=age,
                                  health="stale" if age > 600 else "active")
                    write_json(status_path, status)
                    print(f"{status['stage']}: {progress.get('state', 'initializing')} "
                          f"step={progress.get('step')} wave={progress.get('wave')} "
                          f"heartbeat_age_s={age:.0f}", flush=True)
                    last_report = elapsed
                time.sleep(1)
            status["exit_code"] = process.returncode
            status["progress"] = read_json(directory / "progress.json")
            if (stop_file.exists() and status["progress"].get("state") != "finished"
                    or process.returncode in {-signal.SIGINT, 130}):
                raise InterruptedError("ARL stop requested.")
            if process.returncode != 0:
                raise subprocess.CalledProcessError(process.returncode, command)
        finally:
            # Avoid leaving a GPU process behind after a supervisor exception.
            if process.poll() is None:
                status["exit_code"] = stop_child(process, sentinel)
            status["elapsed_s"] = time.monotonic() - started
```


### Stage lock 및 재시도

[src/nominal_policy/arl/runner.py:179](src/nominal_policy/arl/runner.py#L179)

동시에 하나의 stage만 실행한다. 중단/실패한 evaluation은 별도 attempt로 보관한다. n회 train 도달 이후에는 예정된 confirmation만 허용한다.

```python
def run_stage(root, experiment, trial, stage, timeout, seed=None):
    """Serialize stage execution and reject launches after a stop or exhausted budget."""
    with (experiment / ".stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = experiment_status(experiment)
        if state["state"] in {"awaiting_debugging", "awaiting_user_feedback", "running"}:
            raise RuntimeError(f"ARL stage blocked: {state['state']}")
        if stage == "train" and state["state"] != "ready":
            raise RuntimeError("Finish the previous evaluation and review before training.")
        if stage == "confirm":
            if {"trial": trial.name, "seed": seed} not in state["pending_confirmations"]:
                raise RuntimeError("Confirmation is not pending for this checkpoint and seed.")
            directory = trial / "confirmation" / f"seed_{seed}"
            directory.parent.mkdir(exist_ok=True)
        else:
            directory = trial / stage
        if stage != "train" and directory.exists():
            previous = read_json(directory / "stage_status.json")
            if previous.get("state") in {"failed", "interrupted"}:
                directory.rename(directory.with_name(f"{directory.name}_attempt_{time.time_ns()}"))
        _run_stage(root, experiment, trial, stage, timeout, directory, seed)
```


### 성공 횟수와 연속 학습 오류

[src/nominal_policy/arl/experiment.py:61](src/nominal_policy/arl/experiment.py#L61)

성공 train만 n에 포함한다. 실패 시 연속 오류 횟수를 올리며 성공 또는 중단으로 초기화한다. 연속 2회 오류에 대한 await 상태를 결정한다.

```python
def experiment_status(experiment):
    """Reconstruct successful training count and consecutive errors from durable records."""
    protocol = read_json(experiment / "protocol.json")
    records = attempts(experiment)
    successes = sum(train.get("state") == "succeeded" for _, train, _ in records)
    acknowledged = read_json(experiment / "resume.json").get("after_trial", "")
    errors = 0
    for trial, train, _ in records:
        if trial.name <= acknowledged:
            continue
        state = train.get("state")
        if state == "failed":
            errors += 1
        elif state in {"succeeded", "interrupted"}:
            errors = 0
    active = next(((trial.name, stage["stage"]) for trial, train, play in records
                   for stage in (train, play, *(info for _, info in confirmations(trial)))
                   if stage.get("state") in ACTIVE), None)
    pending = [trial.name for trial, train, play in records
               if train.get("state") == "succeeded"
               and (play.get("state") != "succeeded" or not reviewed(trial))]
    limit = protocol.get("n", 6)
    best = selected_best(experiment, records)
    pending_confirmations = []
    if successes >= limit and not pending and best is not None:
        baseline = next(trial.name for trial, train, _ in records if train.get("state") == "succeeded")
        for trial_name in dict.fromkeys((baseline, best["trial"])):
            for seed in protocol.get("confirmation_seeds", []):
                path = experiment / trial_name / "confirmation" / f"seed_{seed}" / "stage_status.json"
                if read_json(path).get("state") != "succeeded":
                    pending_confirmations.append({"trial": trial_name, "seed": seed})
    if errors >= 2 or (experiment / "DEBUG_STOP").exists():
        state = "awaiting_debugging"
    elif (experiment / "STOP").exists():
        state = "awaiting_user_feedback"
    elif active:
        state = "running"
    elif pending:
        state = "awaiting_evaluation_or_review"
    elif successes >= limit and best is None:
        state = "awaiting_best_selection"
    elif pending_confirmations:
        state = "awaiting_confirmation"
    elif successes >= limit:
        state = "awaiting_user_feedback"
    else:
        state = "ready"
    return {
        "state": state, "successful_trainings": successes, "n": limit,
        "attempted_trainings": sum(bool(train) for _, train, _ in records),
        "consecutive_train_errors": errors, "active": active,
        "pending_trials": pending, "protocol_version": protocol.get("version"),
        "pending_confirmations": pending_confirmations,
        "updated_at": time.time(),
    }
```


### 디버깅 중단 및 보고서

[src/nominal_policy/arl/experiment.py:257](src/nominal_policy/arl/experiment.py#L257)

연속 오류 시 write_debug_consult에서 기존 consult.md를 새로 작성하고 DEBUG_STOP을 기록한다. 원인 로그, 종료 코드, 진행 상태와 재현 command를 남긴 뒤 Codex가 구체적 fix와 검증 계획을 제안하고 사용자와 확인한다. 일반적으로 comparison과 REPORT를 계속 갱신한다.

```python
def refresh(root, experiment):
    """Update the experiment report and stop immediately on the second train error."""
    status = experiment_status(experiment)
    records = attempts(experiment)
    if status["consecutive_train_errors"] >= 2 and not (experiment / "DEBUG_STOP").exists():
        write_debug_consult(root, experiment, records)
    best = write_comparison(experiment, records)
    status["best_trial"] = best["trial"] if best else None
    write_json(experiment / "status.json", status)
    write_report(experiment, status, records, best)
    return status
```


### User feedback 및 version 변경

[src/nominal_policy/arl/experiment.py:321](src/nominal_policy/arl/experiment.py#L321)

현재 실행 중인 stage가 종료된 후 새 protocol version 및 feedback을 보존한다. resume은 사용자 지시에 따라 STOP/DEBUG_STOP을 기록 이력으로 이동하고 재개한다.

```python
def revise_protocol(root, experiment, protocol, feedback):
    """Version user-approved changes while retaining the original experiment evidence."""
    if experiment_status(experiment)["active"]:
        raise RuntimeError("Stop the active stage before revising the protocol.")
    previous = read_json(experiment / "protocol.json")
    protocol = {**previous, **protocol, "version": previous["version"] + 1}
    if type(protocol["n"]) is not int or protocol["n"] <= 0:
        raise ValueError("n must be a positive integer.")
    write_json(experiment / "protocols" / f"protocol_v{protocol['version']:03d}.json", protocol)
    write_json(experiment / "protocol.json", protocol)
    with (experiment / "feedback.md").open("a") as stream:
        stream.write(f"\n## Protocol v{protocol['version']} — {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n"
                     f"{feedback}\n")
    return refresh(root, experiment)
```


### 명령 실행

실제 ARL 시작 시 Isaac Lab interpreter로 다음 명령을 사용한다. 첫 proposal은 `{"weights": {}, "hypothesis": "baseline"}`이며 이후에는 Codex/Claude review에 근거한 기존 weight 후보를 제시한다. 실행 경로는 unique experiment directory로 지정한다.

```bash
python -m nominal_policy.arl.experiment --experiment "$ARL_EXPERIMENT" init     --protocol src/nominal_policy/envs/G1/G1_gait/cfg/arl_protocol.json --n 6
python -m nominal_policy.arl.experiment --experiment "$ARL_EXPERIMENT" new-trial     --proposal "$ARL_PROPOSAL"
python -m nominal_policy.arl.runner --experiment "$ARL_EXPERIMENT"     --trial "$ARL_TRIAL" --stage train --timeout "$ARL_TIMEOUT"
python -m nominal_policy.arl.runner --experiment "$ARL_EXPERIMENT"     --trial "$ARL_TRIAL" --stage play --timeout "$ARL_TIMEOUT"
python -m nominal_policy.arl.experiment --experiment "$ARL_EXPERIMENT" refresh
```

Review 완료 후 decision.json에 best_trial과 다음 weight proposal을 작성한다. n에 도달하면 status.json의 pending_confirmations에 제시된 trial 및 seed를 평가한다.

```bash
python -m nominal_policy.arl.runner --experiment "$ARL_EXPERIMENT"     --trial "$ARL_TRIAL" --stage confirm --seed 201 --timeout "$ARL_TIMEOUT"
touch "$ARL_EXPERIMENT/STOP"
python -m nominal_policy.arl.experiment --experiment "$ARL_EXPERIMENT" revise     --protocol "$ARL_REVISED_PROTOCOL" --feedback "$ARL_FEEDBACK"
python -m nominal_policy.arl.experiment --experiment "$ARL_EXPERIMENT" resume
```

`resume`은 실제 사용자 승인에 따라 실행한다. Herdr 관리 세션에서는 stage command를 별도 pane의 shell에 전달하고, 외부 세션에서는 nohup 또는 독립 process로 실행한다.

### 검증

- Python 3.11, Isaac Sim 5.1, torch 2.7 CUDA 12.8과 RTX 5080 실제 환경 사용.
- 4 env × 48 control step 학습 2회, 4 wave/6 wave play를 각각 수행했다. 최종 smoke에서 24개 episode, train mp4 5개, play mp4 6개, play plot 96개와 실제 checkpoint·CSV를 검증했다.
- 실제 4-step GPU push probe에서 env2 roll 1.5 rad/s, env0 forward 0.4 m/s, env1 lateral 0.5 m/s 및 command 변화가 지정 step에만 반영됨을 확인했다.
- 실제 2400-step 제한의 소규모 train에서 첫 rollout 뒤 STOP을 요청했다. 48 step의 안전 경계에서 종료했고 성공 횟수/연속 오류 횟수는 0, 상태는 awaiting_user_feedback였다.
- CPU synthetic stage 시험에서 실패/중단 제외, 연속 2회 오류 debug consult 및 신규 train 차단, 사용자 재개, n회 종료, confirmation gate를 검증했다.
- Claude와 실제 독립 분석과 교차 critique를 완료했다. 48-step smoke에서 24/24 정책이 조기 실패하여 recovery 18개 event가 미실행됐고, 원본 데이터를 별도 재집계하여 계획 성공률 0, 조건부 recovery null 및 denominator 0을 검증했다. Claude의 KL 검토에서 AISL-RL CooperativeMAPPO update의 kl_threshold 직접 early-stop 분기가 확인되지 않았다. 연구용 수정 범위는 기존 weight로 유지했다.
- 첫 play의 camera close callback 오류는 asset tracking 해제 후 수정하여 다음 실제 play에서 traceback이 사라졌다.
- 실제 smoke 결과 보고서와 전체 artifact는 logs/ARL/G1-gait 아래에 보존했다. 이 checkpoint는 동작 검증용이며 정식 G1-gait baseline 학습은 아직 시작하지 않았다.

### 최종 검증 결과 및 경로

- [기본 6 wave smoke와 Codex/Claude review](/home/aisl/Repos/SPINAL/logs/ARL/G1-gait/smoke_final_20261221_155212/REPORT.md)
- [실제 GPU push 및 command 전환 probe](/home/aisl/Repos/SPINAL/logs/ARL/G1-gait/smoke_final_20261221_155212/push_probe.log)
- [실제 학습 STOP 검증](/home/aisl/Repos/SPINAL/logs/ARL/G1-gait/smoke_stop_20261221_155421/REPORT.md)
- [Confirmation seed 201 검증](/home/aisl/Repos/SPINAL/logs/ARL/G1-gait/smoke_confirm_20261221_155930/REPORT.md) — 4 wave × 4 env, 16개 episode, 4개 실제 mp4, 종료 코드 0, 상태 awaiting_user_feedback. 새 protocol CLI와 conditional recovery 집계를 실제 실행하였다.
- 별도 실제 nonzero subprocess 오류 두 번과 사용자 resume, protocol version 2 생성, 신규 train 차단 검증을 통과했다.
- `python -m compileall -q src/nominal_policy`, `git diff --check`, Automatic RL skill validator 및 독립 신규/변경 함수 docstring 검사(52개 신규 ARL 함수) 통과.
- Production 학습 budget 및 연구 성능은 아직 검증 대상이다. 사용자 ARL 시작 지시를 기다린다.
