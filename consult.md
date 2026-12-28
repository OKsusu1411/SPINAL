# Conclusion

G1-gait Automatic RL 2차 실험을 6회의 성공 학습으로 진행합니다. 이전 trial_002의 교차 보행을 출발점으로 보행 빈도를 줄이고 양팔의 고정된 자세를 자연스러운 동작으로 개선하는 것이 목표입니다. 사용자가 승인한 범위대로 기존 reward weight뿐 아니라 실제 reward 계산에 사용되는 `single_contact_window`, `air_time_threshold`, `z_c`도 조절합니다. 기존 reward 수식을 이용하여 팔의 페널티와 작업 추종 보상을 독립적으로 조절할 수 있게 합니다.

# Logic

- `single_contact_window`는 연속 단일 지지가 지정 시간 이상인 동안 1을 반환하는 계단형 보상의 경계입니다. `air_time_threshold`는 착지 시 `last_air_time - threshold`에서 차감되는 시간이며, 상한이나 목표 시간으로 수렴시키는 항은 아닙니다. 따라서 긴 한쪽 지지로 되돌아가는지 함께 확인해야 합니다. `time_period`는 현재 G1-gait reward에서 참조되지 않습니다. 종료 조건과 학습 파라미터는 고정하여 비교 기준을 유지합니다.
- 이전 trial_002의 이동 평균 cadence는 좌/우 1.899/1.866 Hz, swing 0.196/0.209 s, swing asymmetry 0.168입니다. 정상 속도에서 발당 0.8–1.5 Hz, swing 0.25초 이상을 우선 검토하며 속도별로 나누어 좌우 대칭·교대 착지·미끄러짐·추종·균형을 관측합니다. 이 범위는 이번 실험에서 사용할 정성적 판단의 출발점입니다.
- 팔 agent의 action rate 및 joint velocity 비용을 독립 조절하고 기존 속도/heading 추종 reward를 팔에도 선택적으로 제공하여 운동의 작업 기여를 유도합니다. 계수 기본값은 기존 reward와 동일하게 설정합니다. 팔의 운동량 자체를 직접 보상하는 항을 추가하면 과도한 흔들기 가능성이 있어 우선 현재 task reward의 계수를 이용합니다.
- 평가에서는 양측 shoulder/hip pitch의 기본 자세 대비 각도·속도, 양팔 각도의 p95−p05 변화폭, 평균 offset, 상관 관계와 팔/몸통의 속도 RMS를 기록합니다. 상관은 변동이 거의 없으면 결측입니다. 동일 조건에서 걷기와 정지 동작을 분리하고 영상으로 검토합니다.
- 이전 best와 trial_002 checkpoint를 v2 조건에서 다시 평가합니다. 초기 root x/y 속도 및 yaw 각속도에 작은 seed 기반 변동을 주어 독립 confirmation을 개선합니다. 초기 자세, command/push schedule 및 학습 seed 42는 유지합니다. 재평가 및 소규모 검증은 6회 학습 예산에 포함하지 않습니다.
- 성공한 학습마다 원시 기록과 영상, 양 agent의 독립 분석 및 교차 검토를 저장하고 다음 reward parameter를 결정합니다. 6회 이후 baseline/best의 별도 seed 확인 평가 및 최종 보고서를 정리합니다. STOP 및 연속 2회 학습 오류 시 기존 지침에 따라 중단합니다. 사용자 보고서는 한국어 존댓말, 내부 분석과 Claude 대화는 영어로 작성합니다.

# Code

## Codex 소유 변경 사항

아래 diff는 현재 checkout에 적용할 정확한 코드입니다. 기존 CLI 및 snapshot 파일 이름은 호환성을 위해 유지합니다.

```diff
--- a/src/nominal_policy/main/train.py
+++ b/src/nominal_policy/main/train.py
@@ -101,11 +101,16 @@
         weights = json.loads(Path(args_cli.arl_weights).read_text())
         if not isinstance(weights, dict):
             raise ValueError("Reward weights must be a JSON object.")
+        # Tune active reward parameters without changing reset or termination rules.
+        reward_parameters = {name for name in dir(env_cfg) if name.startswith("w_")}
+        reward_parameters.update({"single_contact_window", "air_time_threshold", "z_c"})
         for key, value in weights.items():
-            if not key.startswith("w_") or not hasattr(env_cfg, key):
-                raise ValueError(f"Unknown reward weight: {key}")
+            if key not in reward_parameters or not hasattr(env_cfg, key):
+                raise ValueError(f"Unknown reward parameter: {key}")
             if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
-                raise ValueError(f"Invalid reward weight: {key}")
+                raise ValueError(f"Invalid reward parameter: {key}")
+            if key in {"single_contact_window", "z_c"} and value <= 0:
+                raise ValueError(f"Reward parameter must be positive: {key}")
             setattr(env_cfg, key, float(value))
         env_cfg.collect_arl_metrics = True
     if args_cli.train_steps is not None:
@@ -127,8 +132,8 @@
         log_dir = os.path.abspath(args_cli.output_dir)
         Path(log_dir).mkdir(parents=True, exist_ok=True)
     if args_cli.arl_weights is not None:
-        actual_weights = {name: getattr(env_cfg, name) for name in dir(env_cfg)
-                          if name.startswith("w_")}
+        # Preserve reward thresholds and arm-specific coefficients in every snapshot.
+        actual_weights = {name: getattr(env_cfg, name) for name in sorted(reward_parameters)}
         Path(log_dir, "weights.json").write_text(json.dumps(actual_weights, indent=2))
         publish_progress(log_dir, "initializing", step=0, total_steps=cfg["train"]["timesteps"])
         if args_cli.video:
--- a/src/nominal_policy/main/play_arl.py
+++ b/src/nominal_policy/main/play_arl.py
@@ -91,7 +91,7 @@
     return agent


-def build_env_cfg(cfg):
+def build_env_cfg(cfg, protocol):
     """Use the training env config, but remove random pushes/yaw and track one robot per view."""
     env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
     env_cfg.seed = args.seed
@@ -104,6 +104,11 @@
     env_cfg.events.push_robot = None
     # Fixed initial yaw makes world-frame commands and pushes comparable across candidates.
     env_cfg.events.reset_base.params["pose_range"]["yaw"] = (0.0, 0.0)
+    # A frozen seed-dependent initial velocity range makes confirmations distinct.
+    for axis, bounds in protocol.get("evaluation_reset_velocity", {}).items():
+        if axis not in ("x", "y", "yaw") or len(bounds) != 2 or not all(map(math.isfinite, bounds)) or bounds[0] > bounds[1]:
+            raise ValueError(f"Invalid evaluation reset velocity range: {axis}")
+        env_cfg.events.reset_base.params["velocity_range"][axis] = tuple(bounds)
     # Commands are overwritten every step; a long resampling time just avoids needless resamples.
     env_cfg.commands.resampling_time_range = (20.0, 20.0)
     env_cfg.plotter = None
@@ -138,7 +143,7 @@
                      completed_episodes=0)

     cfg = load_cfg_from_registry(args.task, "rl_mappo_cfg_entry_point")
-    env_cfg = build_env_cfg(cfg)
+    env_cfg = build_env_cfg(cfg, protocol)
     raw_env = G1GaitARLEnv(cfg=env_cfg, render_mode="rgb_array")
     raw_env.arl_render_passes = args.render_passes
     dt = raw_env.step_dt
@@ -149,6 +154,7 @@
         "num_envs": args.num_envs, "episodes_per_env": args.episodes,
         "step_dt": dt, "max_episode_steps": horizon,
         "protocol_version": protocol.get("version"), "recovery_criteria": criteria,
+        "reset_velocity_range": env_cfg.events.reset_base.params["velocity_range"],
         "command_frame": "world xy (m/s), initial yaw 0",
         "push_frame": "body-frame root velocity delta [vx, vy, vz, wx, wy, wz] applied before physics",
         "video_quadrants": {"top_left": 0, "top_right": 1, "bottom_left": 2, "bottom_right": 3},
@@ -185,6 +191,11 @@
             try:
                 # Full reset of all four envs; the reset frame starts the recording.
                 obs, _, infos = env.reset()
+                # Capture the actual pre-action initial state for matched-seed verification.
+                initial = torch.cat((raw_env._robot.data.root_lin_vel_w,
+                                     raw_env._robot.data.root_ang_vel_w), dim=-1)
+                (output / f"initial_velocity_wave_{wave_id:02d}.json").write_text(
+                    json.dumps(initial.cpu().tolist(), indent=2))
                 with torch.no_grad():
                     for step in range(horizon):
                         if stop_requested():
--- a/src/nominal_policy/arl/experiment.py
+++ b/src/nominal_policy/arl/experiment.py
@@ -3,6 +3,7 @@
 import argparse
 import csv
 import json
+import math
 import shlex
 import shutil
 import subprocess
@@ -193,8 +194,17 @@
                ("episodes", "failed"), ("segments", "gait_score"))
     for version in versions:
         frame = data[data["protocol_version"] == version]
-        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
-        for ax, (table, metric) in zip(axes.ravel(), metrics):
+        # Add the new cadence and shoulder diagnostics only when available.
+        extra = tuple(("segments", metric) for metric in (
+            "left_cadence_hz", "right_cadence_hz", "swing_s_asymmetry",
+            "left_shoulder_pitch_range_rad", "right_shoulder_pitch_range_rad",
+            "shoulder_pitch_lr_corr") if metric in set(frame["metric"]))
+        panels = metrics + extra if int(version) >= 2 else metrics
+        fig, axes = plt.subplots(math.ceil(len(panels) / 2), 2,
+                                 figsize=(12, 4 * math.ceil(len(panels) / 2)))
+        for ax in axes.ravel()[len(panels):]:
+            ax.set_visible(False)
+        for ax, (table, metric) in zip(axes.ravel(), panels):
             selected = frame[(frame["table"] == table) & (frame["metric"] == metric)]
             if table == "segments":
                 selected = selected[selected["mode"] == "moving"]
```

## Claude 담당 변경 사항

`src/nominal_policy/envs/G1/G1_gait/G1_gait_env_cfg.py`의 reward 구간에는 기본값이 기존 수식과 동등한 독립 팔 계수를 추가합니다.

```python
# Arm-specific coefficients; defaults preserve the original reward.
w_arm_action_rate_scale: float = 1.0
w_arm_joint_vel_scale: float = 1.0
w_arm_joint_torque_scale: float = 1.0
w_arm_track_lin_vel: float = 0.0
w_arm_track_heading: float = 0.0
```

`G1_gait_env.py`의 `_get_rewards`에서 기존 arm velocity, torque, action rate 항에 각각 해당 scale을 곱하고 기존 `lin_vel_rewards`와 `heading_rewards`에 팔 전용 weight를 곱하여 더합니다. `extras["reward"]`에 팔 tracking raw 항을 기록합니다. `_collect_arl_metrics`에서는 좌우 순서를 명시한 shoulder/hip pitch joint ID를 사용하여 pre-reset 시점의 각도 편차와 속도를 로깅합니다. `src/nominal_policy/arl/metrics.py`의 `train_metric_values`, `summarize_episode`, `trajectory_frame`, `save_play_plots`를 연결하여 실제 effective weight, 양팔 움직임과 양팔/다리 관계, 물리적 arm/torso 속도, 별도의 상체 시계열 plot을 산출합니다. 상세 실제 diff는 구현 후 이 문서에 포함합니다.

## 검증

Isaac Lab 환경에서 syntax check 및 최소 환경 수의 짧은 train을 수행하고 reward parameter snapshot, 새 metric, finite loss, checkpoint 및 영상 기록을 확인합니다. 이어서 기존 checkpoint를 4개 env, 6 wave 조건으로 재평가하여 새 metric 및 reset seed 기록을 검증합니다. 정식 학습은 동일한 Herdr foreground pane에서 4096 env / 63984 step을 사용합니다.

## Protocol v2

`src/nominal_policy/envs/G1/G1_gait/cfg/arl_protocol.json`에서 version=2, n=6, 유효 reward parameter 허용 범위, 3개 이내 동시 변경, 이전 trial_000/002 reference, x/y/yaw 초기 속도 범위 ±0.05, 보행과 팔 동작의 soft target 및 내부/보고서 언어를 명시합니다. 최종 JSON 설정은 이 문서 끝에 포함합니다.

```json
{
  "version": 2,
  "task": "G1-gait",
  "algorithm": "MAPPO",
  "model": "Shared",
  "n": 6,
  "train_seed": 42,
  "train_envs": 4096,
  "train_steps": 63984,
  "eval_seed": 101,
  "eval_envs": 4,
  "eval_episodes": 6,
  "confirmation_seeds": [
    201,
    301
  ],
  "scenario_source": "nominal_policy.arl.g1_gait.DEFAULT_WAVES",
  "weight_scope": "all active nonnegative reward cfg weights and single_contact_window, air_time_threshold, z_c; arm-specific coefficients; frozen termination rules and environment/optimizer settings",
  "candidate_max_changed_weights": 3,
  "consecutive_train_error_limit": 2,
  "train_count": "verified_successes",
  "recovery": {
    "velocity_error_mps": 0.2,
    "tilt_rad": 0.2,
    "hold_s": 0.5
  },
  "comparison": {
    "failure_rate_increase": 0.02,
    "survival_decrease_s": 0.2,
    "tracking_tilt_relative_increase": 0.05,
    "tracking_tilt_absolute_increase": 0.02,
    "gait_score": "0.50*alternation + 0.25*cadence_balance + 0.25*min(min_cadence_hz, 1)",
    "gait_score_role": "legacy diagnostic only; select via cadence, swing symmetry, posture, arm dynamics and task performance",
    "cadence_hz_per_foot_soft_targets": {
      "slow_0.4": [
        0.6,
        1.2
      ],
      "normal_0.8": [
        0.8,
        1.5
      ],
      "fast_1.2": [
        1.0,
        1.7
      ]
    },
    "swing_duration_soft_min_s": 0.25,
    "swing_asymmetry_soft_max": 0.6,
    "arm_pitch_range_soft_rad": [
      0.1,
      0.6
    ],
    "arm_coordination": "inspect signed shoulder/shoulder and shoulder/hip correlation, angular velocity, static offset, torso motion; check video and reject flailing or excessive standing movement",
    "segment_interpretation": "separate stand/moving; report full segments and steady windows excluding first 2 s after reset or command change and recovery after pushes; short/failed trajectories remain in failure denominator",
    "gates_reference": "Safety failure and survival gates versus replayed prior trial_000; tracking and tilt relative to replayed prior trial_002 using previous tolerances. Prefer eligible new candidate with improved symmetric cadence and arm dynamics. If none eligible, label local best provisional; do not claim it supersedes previous best."
  },
  "metrics": {
    "train": [
      "reward",
      "weighted_rewards",
      "episode_length",
      "policy_loss",
      "value_loss",
      "entropy_loss",
      "approx_kl",
      "learning_rate",
      "physical_metrics",
      "shoulder_pitch_deviation",
      "shoulder_pitch_velocity",
      "arm_joint_velocity",
      "torso_joint_velocity"
    ],
    "play": [
      "failure_rate",
      "survival_s",
      "velocity_rmse_mps",
      "heading_rmse_rad",
      "tilt_rms_rad",
      "tilt_p95_rad",
      "root_height_mean_m",
      "vertical_velocity_rms_mps",
      "contact_ratios",
      "cadence_hz",
      "swing_stance_time",
      "alternation",
      "gait_score",
      "stand_drift_m",
      "stand_speed_rms_mps",
      "stand_touchdowns",
      "stance_ankle_speed_rms_mps",
      "action_rate_rms",
      "absolute_work_per_distance",
      "transition_recovery",
      "push_recovery",
      "shoulder_pitch_range_rad",
      "shoulder_pitch_offset_rad",
      "shoulder_pitch_lr_corr",
      "shoulder_hip_pitch_corr",
      "arm_joint_velocity_rms",
      "torso_joint_velocity_rms",
      "initial_root_velocity"
    ]
  },
  "evaluation_reset_velocity": {
    "x": [
      -0.05,
      0.05
    ],
    "y": [
      -0.05,
      0.05
    ],
    "yaw": [
      -0.05,
      0.05
    ]
  },
  "reference_experiment": "arl_20261221_191741",
  "reference_trials": [
    "trial_000",
    "trial_002"
  ],
  "internal_language": "English",
  "user_report_language": "polite Korean"
}
```

## 공통 stage artifact 검증

`src/nominal_policy/arl/runner.py`의 train 및 play 검증에서는 실제 적용된 reward parameter 일치 여부, 새 상체 plot과 segment metric, reset 기록을 검증합니다. 기존 play 검증을 공통 함수로 분리하여 이전 checkpoint를 평가할 때도 동일한 기준을 사용합니다.

```diff
--- a/src/nominal_policy/arl/runner.py
+++ b/src/nominal_policy/arl/runner.py
@@ -126,6 +126,11 @@
         raise RuntimeError("Training did not reach the required final step.")
     checkpoint = directory / f"agent_{target}.pt"
     require_files(directory, [checkpoint.name, "weights.json"])
+    # Validate the effective configuration against the submitted candidate.
+    actual = read_json(directory / "weights.json")
+    for key, value in proposal["weights"].items():
+        if actual.get(key) != value:
+            raise RuntimeError(f"Reward parameter mismatch: {key}")
     status["state"] = "verifying_artifacts"
     write_json(directory / "stage_status.json", status)
     export_train_metrics(root, directory)
@@ -146,7 +151,7 @@
     videos = verify_videos(directory / "videos")
     if target >= 4000 and len(videos) != 5:
         raise RuntimeError("Expected five training video clips.")
-    write_json(trial / "weights.json", read_json(directory / "weights.json"))
+    write_json(trial / "weights.json", actual)
     status["checkpoint"] = str(checkpoint)


@@ -162,13 +167,18 @@
                  "--num_envs", 4, "--episodes", protocol["eval_episodes"],
                  "--protocol", trial.parent / "protocol.json"],
                 directory, stop_file, timeout, status)
+    status["state"] = "verifying_artifacts"
+    write_json(directory / "stage_status.json", status)
+    verify_play_artifacts(directory, protocol)
+
+
+def verify_play_artifacts(directory, protocol):
+    """Validate complete play evidence for a trial or an external reference replay."""
     waves = protocol["eval_episodes"]
     progress = read_json(directory / "progress.json")
     if (progress.get("state") != "finished" or progress.get("wave") != waves
             or progress.get("completed_episodes") != 4 * waves):
         raise RuntimeError("Play did not complete all planned episodes.")
-    status["state"] = "verifying_artifacts"
-    write_json(directory / "stage_status.json", status)
     require_files(directory, ["trajectory.csv", "episodes.csv", "segments.csv",
                               "recovery.csv", "summary.csv", "summary.json",
                               "scenario_manifest.json"])
@@ -177,12 +187,23 @@
     expected = [(wave, env) for wave in range(waves) for env in range(4)]
     if sorted(episodes) != expected:
         raise RuntimeError("Evaluation episode IDs are incomplete or duplicated.")
+    plots = ["tracking.png", "gait.png", "action_rate.png", "episode_distributions.png"]
+    if protocol.get("version", 1) >= 2:
+        plots.append("upper_body.png")
+        with (directory / "segments.csv").open(newline="") as stream:
+            columns = csv.DictReader(stream).fieldnames or []
+        required = {"left_shoulder_pitch_range_rad", "right_shoulder_pitch_range_rad",
+                    "shoulder_pitch_lr_corr"}
+        if not required.issubset(columns):
+            raise RuntimeError("Upper-body segment metrics are missing.")
     for wave in range(waves):
         verify_videos(directory / "videos" / f"wave_{wave:02d}")
+        if protocol.get("evaluation_reset_velocity"):
+            initial = read_json(directory / f"initial_velocity_wave_{wave:02d}.json")
+            if len(initial) != 4 or any(len(row) != 6 or not all(map(math.isfinite, row)) for row in initial):
+                raise RuntimeError("Invalid initial root velocity evidence.")
         for env in range(4):
-            require_files(directory / "plots" / f"wave_{wave:02d}" / f"env_{env}",
-                          ["tracking.png", "gait.png", "action_rate.png",
-                           "episode_distributions.png"])
+            require_files(directory / "plots" / f"wave_{wave:02d}" / f"env_{env}", plots)


 def run_stage(root, experiment, trial, stage, timeout, seed=None):
```

## 실제 팔 reward 및 metric 코드

Claude가 담당한 세 파일을 검토했습니다. 상체 plot에서는 허리 각도(rad)와 관절 속도(rad/s)를 분리하여 표시하도록 반영했습니다. 실제 diff는 아래와 같습니다.

```diff
diff --git a/src/nominal_policy/arl/metrics.py b/src/nominal_policy/arl/metrics.py
index e0935de..b4373a3 100644
--- a/src/nominal_policy/arl/metrics.py
+++ b/src/nominal_policy/arl/metrics.py
@@ -24,6 +24,27 @@ for group in ("Arm", "Leg"):
         f"{group}_Torque": "w_joint_torque", f"{group}_Vel": "w_joint_vel",
         f"{group}_Action_Rate": "w_action_rate",
     })
+# Arm penalties use the shared weight times an arm-only scale; arm tracking has its own weight.
+REWARD_WEIGHTS.update({
+    "Arm_Torque": ("w_joint_torque", "w_arm_joint_torque_scale"),
+    "Arm_Vel": ("w_joint_vel", "w_arm_joint_vel_scale"),
+    "Arm_Action_Rate": ("w_action_rate", "w_arm_action_rate_scale"),
+    "Arm_Linear_Velocity": "w_arm_track_lin_vel",
+    "Arm_Heading": "w_arm_track_heading",
+})
+
+# Correlations are reported only when both signals move at least this much (p95 - p05).
+MIN_DYNAMIC_RANGE_RAD = 0.05
+MIN_CORRELATION_SAMPLES = 25
+
+
+def effective_weight(cfg, name):
+    """Return the product of the configured weights applied to a raw reward tag."""
+    names = REWARD_WEIGHTS[name]
+    weight = 1.0
+    for attr in (names,) if isinstance(names, str) else names:
+        weight *= getattr(cfg, attr)
+    return weight


 def train_metric_values(data, raw_rewards, cfg):
@@ -49,10 +70,20 @@ def train_metric_values(data, raw_rewards, cfg):
         td = data["touchdown"][:, idx]
         values[f"Physical / {side}_touchdown_fraction"] = td
         values[f"Physical / {side}_swing_sum_s"] = data["last_air_s"][:, idx] * td
-    for tag, raw in raw_rewards.items():
+        if "shoulder_pitch_dev_rad" in data:
+            values[f"Physical / {side}_shoulder_pitch_dev_rad"] = data["shoulder_pitch_dev_rad"][:, idx]
+            values[f"Physical / {side}_shoulder_pitch_abs_dev_rad"] = data["shoulder_pitch_dev_rad"][:, idx].abs()
+            values[f"Physical / {side}_shoulder_pitch_vel_sq"] = data["shoulder_pitch_vel_rps"][:, idx].square()
+    if "arm_joint_vel_rms_rps" in data:
+        # Means of squared instantaneous RMS give per-joint mean squares.
+        values["Physical / arm_joint_vel_sq"] = data["arm_joint_vel_rms_rps"].square()
+        values["Physical / arm_joint_dev_sq"] = data["arm_joint_dev_rms_rad"].square()
+        values["Physical / torso_joint_vel_sq"] = data["torso_joint_vel_rms_rps"].square()
+        values["Physical / torso_joint_dev_sq"] = data["torso_joint_dev_rms_rad"].square()
+    for tag, raw in (raw_rewards or {}).items():
         name = tag.split(" / ")[-1]
         if name in REWARD_WEIGHTS:
-            values[f"Weighted / {name}"] = raw * getattr(cfg, REWARD_WEIGHTS[name])
+            values[f"Weighted / {name}"] = raw * effective_weight(cfg, name)
     means = torch.stack([value.float().mean() for value in values.values()]).cpu().tolist()
     return dict(zip(values, means))

@@ -122,6 +153,64 @@ def summarize_episode(data, dt):
     balance = min(left, right) / max(left, right) if max(left, right) else 0.0
     row["gait_score"] = (0.5 * (row["alternation_ratio"] or 0.0)
                          + 0.25 * balance + 0.25 * min(min(left, right), 1.0))
+    # Upper-body metrics exist only for traces recorded with the extended logger.
+    if "shoulder_pitch_dev_rad" in data:
+        row.update(summarize_upper_body(data))
+    return row
+
+
+def summarize_upper_body(data):
+    """Measure shoulder swing amplitude, offset, coordination and arm/torso joint motion."""
+    shoulder, hip = data["shoulder_pitch_dev_rad"], data["hip_pitch_dev_rad"]
+
+    def spread(values):
+        """Return the p95 - p05 range, which ignores brief spikes."""
+        return float(np.percentile(values, 95) - np.percentile(values, 5)) if len(values) else None
+
+    def rms(values):
+        """Return the root mean square for available samples."""
+        return float(np.sqrt(np.mean(np.square(values)))) if len(values) else None
+
+    def corr(a, b):
+        """Pearson correlation, missing when either signal is too short or nearly static."""
+        if len(a) < MIN_CORRELATION_SAMPLES:
+            return None
+        if min(spread(a), spread(b)) < MIN_DYNAMIC_RANGE_RAD or a.std() == 0 or b.std() == 0:
+            return None
+        return float(np.corrcoef(a, b)[0, 1])
+
+    def mean_of(*values):
+        """Average the available values, or None when all are missing."""
+        values = [value for value in values if value is not None]
+        return float(np.mean(values)) if values else None
+
+    row = {}
+    for idx, side in enumerate(("left", "right")):
+        other = 1 - idx
+        row[f"{side}_shoulder_pitch_range_rad"] = spread(shoulder[:, idx])
+        row[f"{side}_shoulder_pitch_offset_rad"] = float(shoulder[:, idx].mean()) if len(shoulder) else None
+        row[f"{side}_shoulder_pitch_vel_rms_rps"] = rms(data["shoulder_pitch_vel_rps"][:, idx])
+        row[f"{side}_hip_pitch_range_rad"] = spread(hip[:, idx])
+        row[f"{side}_hip_pitch_vel_rms_rps"] = rms(data["hip_pitch_vel_rps"][:, idx])
+        row[f"{side}_shoulder_same_hip_pitch_corr"] = corr(shoulder[:, idx], hip[:, idx])
+        row[f"{side}_shoulder_opposite_hip_pitch_corr"] = corr(shoulder[:, idx], hip[:, other])
+        if "arm_other_dev_rms_rad" in data:
+            row[f"{side}_arm_other_offset_rms_rad"] = rms(data["arm_other_dev_rms_rad"][:, idx])
+            row[f"{side}_arm_other_vel_rms_rps"] = rms(data["arm_other_vel_rms_rps"][:, idx])
+    row["shoulder_pitch_lr_corr"] = corr(shoulder[:, 0], shoulder[:, 1])
+    row["shoulder_same_hip_pitch_corr"] = mean_of(row["left_shoulder_same_hip_pitch_corr"],
+                                                  row["right_shoulder_same_hip_pitch_corr"])
+    row["shoulder_opposite_hip_pitch_corr"] = mean_of(row["left_shoulder_opposite_hip_pitch_corr"],
+                                                      row["right_shoulder_opposite_hip_pitch_corr"])
+    # Time RMS of the per-step joint RMS equals the RMS over all joints and samples.
+    for name, key in (("arm_joint_velocity_rms_rps", "arm_joint_vel_rms_rps"),
+                      ("arm_joint_offset_rms_rad", "arm_joint_dev_rms_rad"),
+                      ("torso_joint_velocity_rms_rps", "torso_joint_vel_rms_rps"),
+                      ("torso_joint_offset_rms_rad", "torso_joint_dev_rms_rad")):
+        row[name] = rms(data[key])
+    row["waist_yaw_offset_rad"] = float(data["waist_yaw_dev_rad"].mean()) if len(shoulder) else None
+    row["waist_yaw_range_rad"] = spread(data["waist_yaw_dev_rad"])
+    row["waist_yaw_vel_rms_rps"] = rms(data["waist_yaw_vel_rps"])
     return row


@@ -204,6 +293,9 @@ def save_play_plots(trace, episodes, output):
     fig.savefig(output / "action_rate.png", dpi=150)
     plt.close(fig)

+    if "shoulder_pitch_dev_rad_left" in trace:
+        save_upper_body_plot(trace, output)
+
     keys = ["velocity_rmse_mps", "tilt_rms_rad", "gait_score", "survival_s"]
     fig, axes = plt.subplots(2, 2, figsize=(10, 7))
     for ax, key in zip(axes.ravel(), keys):
@@ -213,6 +305,36 @@ def save_play_plots(trace, episodes, output):
     fig.savefig(output / "episode_distributions.png", dpi=150)
     plt.close(fig)

+def save_upper_body_plot(trace, output):
+    """Plot shoulder/hip pitch deviation, shoulder velocity and arm/torso joint motion."""
+    time = trace["time_s"]
+    fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
+    for side, color in (("left", "tab:blue"), ("right", "tab:orange")):
+        axes[0].plot(time, trace[f"shoulder_pitch_dev_rad_{side}"], color=color, label=f"{side} shoulder")
+        axes[0].plot(time, trace[f"hip_pitch_dev_rad_{side}"], "--", color=color, alpha=0.6,
+                     label=f"{side} hip")
+        axes[1].plot(time, trace[f"shoulder_pitch_vel_rps_{side}"], color=color, label=f"{side} shoulder")
+    axes[2].plot(time, trace["arm_joint_vel_rms_rps"], label="arm joint RMS")
+    axes[2].plot(time, trace["torso_joint_vel_rms_rps"], label="torso joint RMS")
+    axes[2].plot(time, trace["waist_yaw_vel_rps"], "--", label="waist yaw velocity")
+    axes[3].plot(time, trace["waist_yaw_dev_rad"], label="waist yaw deviation")
+    labels = ("Pitch deviation (rad)", "Shoulder pitch velocity (rad/s)",
+              "Joint velocity (rad/s)", "Waist yaw deviation (rad)")
+    # Mark command transitions so walking and standing windows are easy to separate.
+    world_cmd = trace[["command_world_xy_x", "command_world_xy_y"]].to_numpy()
+    changes = np.flatnonzero((np.diff(world_cmd, axis=0) != 0).any(axis=1)) + 1
+    for ax, label in zip(axes, labels):
+        for idx in changes:
+            ax.axvline(time.iloc[idx], color="tab:green", linestyle="--", alpha=0.6)
+        ax.set_ylabel(label)
+        ax.legend(loc="upper right", fontsize=8)
+        ax.grid(alpha=0.3)
+    axes[-1].set_xlabel("Time (s)")
+    fig.tight_layout()
+    fig.savefig(output / "upper_body.png", dpi=150)
+    plt.close(fig)
+
+
 def summarize_segments(data, dt, identity):
     """Split a trajectory at world-frame command changes and evaluate each task mode."""
     command = data["command_world_xy"]
diff --git a/src/nominal_policy/envs/G1/G1_gait/G1_gait_env.py b/src/nominal_policy/envs/G1/G1_gait/G1_gait_env.py
index f1eb82d..3a89098 100644
--- a/src/nominal_policy/envs/G1/G1_gait/G1_gait_env.py
+++ b/src/nominal_policy/envs/G1/G1_gait/G1_gait_env.py
@@ -30,6 +30,19 @@ class G1GaitEnv(G1BaseEnv):
             feet = ["left_ankle_roll_link", "right_ankle_roll_link"]
             self.arl_foot_ids, _ = self._robot.find_bodies(feet, preserve_order=True)
             self.arl_contact_ids, _ = self.contact_sensors.find_bodies(feet, preserve_order=True)
+            # Explicit [left, right] joint order for upper-body diagnostics.
+            def side_ids(name):
+                ids, _ = self._robot.find_joints([f"left_{name}", f"right_{name}"], preserve_order=True)
+                return ids
+            self.arl_shoulder_pitch_ids = side_ids("shoulder_pitch_joint")
+            self.arl_hip_pitch_ids = side_ids("hip_pitch_joint")
+            # Shoulder roll/yaw and elbow per side, summarized as RMS.
+            self.arl_arm_other_ids = [
+                self._robot.find_joints([f"{side}_shoulder_roll_joint", f"{side}_shoulder_yaw_joint",
+                                         f"{side}_elbow_joint"], preserve_order=True)[0]
+                for side in ("left", "right")
+            ]
+            self.arl_waist_yaw_ids, _ = self._robot.find_joints(["waist_yaw_joint"])

         # Store one observation history per policy.
         policy_ids = self.cfg.possible_agents if self.cfg.num_agents > 1 else ("policy",)
@@ -374,13 +387,17 @@ class G1GaitEnv(G1BaseEnv):
                          self.cfg.w_lin_vel_z       * lin_vel_z_penalty               + \
                          self.cfg.w_termination     * terminate_penalty

+        # Arm penalties use shared weights times arm-only scales (1.0 keeps the original value).
+        # Arm tracking terms reuse the leg tracking rewards and are appended last, so 0.0 is a no-op.
         arm_specific_rewards = self.cfg.w_deviation_arm       * joint_deviation_reward_arm       + \
                                self.cfg.w_limits              * joint_limit_penalty_arm          + \
                                self.cfg.w_joint_torque_limit  * joint_torque_limit_penalty_arm   + \
-                               self.cfg.w_joint_torque        * joint_torque_penalty_arm         + \
-                               self.cfg.w_joint_vel           * joint_vel_penalty_arm            + \
+                               self.cfg.w_joint_torque * self.cfg.w_arm_joint_torque_scale * joint_torque_penalty_arm + \
+                               self.cfg.w_joint_vel    * self.cfg.w_arm_joint_vel_scale    * joint_vel_penalty_arm    + \
                                self.cfg.w_deviation_torso     * joint_deviation_reward_torso     + \
-                               self.cfg.w_action_rate         * action_rate_penalty_arm
+                               self.cfg.w_action_rate  * self.cfg.w_arm_action_rate_scale  * action_rate_penalty_arm  + \
+                               self.cfg.w_arm_track_lin_vel   * lin_vel_rewards                  + \
+                               self.cfg.w_arm_track_heading   * heading_rewards

         leg_specific_rewards = self.cfg.w_track_lin_vel       * lin_vel_rewards                 + \
                                self.cfg.w_support_xy          * support_xy_penalty              + \
@@ -425,6 +442,9 @@ class G1GaitEnv(G1BaseEnv):
             "Diagnostics / Feet_Touchdown_Air_Time_s": (last_air_time * touchdown).mean(dim=-1),
             "Task Reward / Leg_Linear_Velocity"    : lin_vel_rewards,
             "Task Reward / Leg_Hip_XZ_Deviation"  : joint_deviation_reward_hip_xz,
+            # Raw arm tracking terms; their weights are the arm-only coefficients.
+            "Task Reward / Arm_Linear_Velocity"    : lin_vel_rewards,
+            "Task Reward / Arm_Heading"            : heading_rewards,

             # ==========================================
             # Task Penalty (-)
@@ -481,6 +501,13 @@ class G1GaitEnv(G1BaseEnv):
         liftoff = sensor.compute_first_air(self.step_dt, abs_tol=tol)[:, cols] & (last_stance > 0)
         arm_delta = self.actions["arm"] - self.prev_actions["arm"]
         leg_delta = self.actions["leg"] - self.prev_actions["leg"]
+        # Pre-reset joint deviation from the default pose and joint velocity.
+        default = self._robot.data.default_joint_pos
+        def deviation(ids):
+            return self.joint_pos[:, ids] - default[:, ids]
+        def rms(x):
+            return x.square().mean(-1).sqrt()
+        arm_other = [(rms(deviation(ids)), rms(self.joint_vel[:, ids])) for ids in self.arl_arm_other_ids]
         values = {
             "command_world_xy": self.command_inputs_w[:, :2],
             "vertical_velocity_mps": self.root_lin_vel_w[:, 2],
@@ -501,6 +528,20 @@ class G1GaitEnv(G1BaseEnv):
             "leg_action_rate_sq": leg_delta.square().mean(-1) / self.step_dt ** 2,
             "power_w": (self._robot.data.applied_torque * self.joint_vel).abs().sum(-1),
             "speed_mps": self.root_lin_vel_w[:, :2].norm(dim=-1),
+            # Two-column entries are [left, right].
+            "shoulder_pitch_dev_rad": deviation(self.arl_shoulder_pitch_ids),
+            "shoulder_pitch_vel_rps": self.joint_vel[:, self.arl_shoulder_pitch_ids],
+            "hip_pitch_dev_rad": deviation(self.arl_hip_pitch_ids),
+            "hip_pitch_vel_rps": self.joint_vel[:, self.arl_hip_pitch_ids],
+            "arm_other_dev_rms_rad": torch.stack([dev for dev, _ in arm_other], dim=-1),
+            "arm_other_vel_rms_rps": torch.stack([vel for _, vel in arm_other], dim=-1),
+            # Instantaneous RMS across all arm (shoulder/elbow/wrist) and torso joints.
+            "arm_joint_dev_rms_rad": rms(deviation(self.arm_all_joint_ids)),
+            "arm_joint_vel_rms_rps": rms(self.joint_vel[:, self.arm_all_joint_ids]),
+            "torso_joint_dev_rms_rad": rms(deviation(self.torso_joint_ids)),
+            "torso_joint_vel_rms_rps": rms(self.joint_vel[:, self.torso_joint_ids]),
+            "waist_yaw_dev_rad": deviation(self.arl_waist_yaw_ids)[:, 0],
+            "waist_yaw_vel_rps": self.joint_vel[:, self.arl_waist_yaw_ids[0]],
             "terminated": terminated,
             "timeout": timeout,
         }
diff --git a/src/nominal_policy/envs/G1/G1_gait/G1_gait_env_cfg.py b/src/nominal_policy/envs/G1/G1_gait/G1_gait_env_cfg.py
index ceda277..3892101 100644
--- a/src/nominal_policy/envs/G1/G1_gait/G1_gait_env_cfg.py
+++ b/src/nominal_policy/envs/G1/G1_gait/G1_gait_env_cfg.py
@@ -53,6 +53,15 @@ class G1GaitEnvCfg(G1BaseEnvCfg):
     w_deviation_torso:   float = 1.0e-2
     w_action_rate:       float = 1.0e-1

+    # Arm-specific coefficients; defaults preserve the original reward.
+    # Scales multiply the shared penalty weights for the arm agent only.
+    w_arm_action_rate_scale:  float = 1.0
+    w_arm_joint_vel_scale:    float = 1.0
+    w_arm_joint_torque_scale: float = 1.0
+    # Optional arm-agent copies of the leg tracking rewards (off by default).
+    w_arm_track_lin_vel:      float = 0.0
+    w_arm_track_heading:      float = 0.0
+
     # Leg rewards
     w_track_lin_vel: float = 5.0
     w_support_xy:     float = 0.0
```

## ARL 지침 갱신

`~/.codex/skills/automatic-rl/SKILL.md`와 `references/review-and-artifacts.md`를 갱신했습니다. 기본 weight-only 범위는 유지하며, 사용자가 확대 승인한 실험에서는 active reward config parameter를 protocol에 기록하고 유효 값을 snapshot하도록 규정했습니다. 내부 작업과 agent 간 대화는 영어, 사용자 채팅 및 보고서는 한국어 존댓말로 진행하는 규칙도 명시했습니다.
