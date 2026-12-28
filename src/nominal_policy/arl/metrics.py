import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


# Map existing raw reward tags to their configured weights.
REWARD_WEIGHTS = {
    "Common_Flat": "w_upright", "Common_Height": "w_track_height",
    "Common_Ang_Vel": "w_track_ang_vel", "Common_Torso_Deviation": "w_deviation_torso",
    "Common_Ang_Vel_XY": "w_ang_vel_xy", "Common_Lin_Vel_Z": "w_lin_vel_z",
    "Common_Termination": "w_termination", "Arm_Deviation": "w_deviation_arm",
    "Leg_Single_Contact": "w_single_contact", "Leg_Feet_Air_Time": "w_feet_air_time",
    "Leg_Linear_Velocity": "w_track_lin_vel", "Leg_Hip_XZ_Deviation": "w_deviation_hip",
    "Leg_Support_XY": "w_support_xy",
}
for group in ("Arm", "Leg"):
    REWARD_WEIGHTS.update({
        f"{group}_Joint_Limit": "w_limits", f"{group}_Torque_Limit": "w_joint_torque_limit",
        f"{group}_Torque": "w_joint_torque", f"{group}_Vel": "w_joint_vel",
        f"{group}_Action_Rate": "w_action_rate",
    })
# Arm penalties use the shared weight times an arm-only scale; arm tracking has its own weight.
REWARD_WEIGHTS.update({
    "Arm_Torque": ("w_joint_torque", "w_arm_joint_torque_scale"),
    "Arm_Vel": ("w_joint_vel", "w_arm_joint_vel_scale"),
    "Arm_Action_Rate": ("w_action_rate", "w_arm_action_rate_scale"),
    "Arm_Linear_Velocity": "w_arm_track_lin_vel",
    "Arm_Ang_Vel": "w_arm_track_ang_vel",
    "Arm_Pose_Stand": "w_arm_pose_stand",
    "Arm_Ang_Momentum": "w_arm_ang_momentum",
})

# Correlations are reported only when both signals move at least this much (p95 - p05).
MIN_DYNAMIC_RANGE_RAD = 0.05
MIN_CORRELATION_SAMPLES = 25


def effective_weight(cfg, name):
    """Return the product of the configured weights applied to a raw reward tag."""
    names = REWARD_WEIGHTS[name]
    weight = 1.0
    for attr in (names,) if isinstance(names, str) else names:
        weight *= getattr(cfg, attr)
    return weight


def train_metric_values(data, raw_rewards, cfg):
    """Reduce batched physical metrics and weighted reward terms for TensorBoard."""
    contact_count = data["contact"].sum(-1)
    values = {
        "Physical / velocity_error_sq": (data["velocity_xy"] - data["command_xy"]).square().sum(-1),
        "Physical / yaw_rate_error_sq": (data["yaw_rate_rps"] - data["command_yaw_rate_rps"]).square(),
        "Physical / tilt_sq": data["tilt_rad"].square(),
        "Physical / root_height_m": data["root_height_m"],
        "Physical / vertical_velocity_sq": data["vertical_velocity_mps"].square(),
        "Physical / termination_fraction": data["terminated"],
        "Physical / completion_fraction": data["terminated"] | data["timeout"],
        "Physical / single_support_ratio": contact_count == 1,
        "Physical / double_support_ratio": contact_count == 2,
        "Physical / flight_ratio": contact_count == 0,
        "Physical / arm_action_rate_sq": data["arm_action_rate_sq"],
        "Physical / leg_action_rate_sq": data["leg_action_rate_sq"],
        "Physical / absolute_power_w": data["power_w"],
        "Physical / speed_mps": data["speed_mps"],
    }
    for idx, side in enumerate(("left", "right")):
        td = data["touchdown"][:, idx]
        values[f"Physical / {side}_touchdown_fraction"] = td
        values[f"Physical / {side}_swing_sum_s"] = data["last_air_s"][:, idx] * td
        if "shoulder_pitch_dev_rad" in data:
            values[f"Physical / {side}_shoulder_pitch_dev_rad"] = data["shoulder_pitch_dev_rad"][:, idx]
            values[f"Physical / {side}_shoulder_pitch_abs_dev_rad"] = data["shoulder_pitch_dev_rad"][:, idx].abs()
            values[f"Physical / {side}_shoulder_pitch_vel_sq"] = data["shoulder_pitch_vel_rps"][:, idx].square()
    if "arm_joint_vel_rms_rps" in data:
        # Means of squared instantaneous RMS give per-joint mean squares.
        values["Physical / arm_joint_vel_sq"] = data["arm_joint_vel_rms_rps"].square()
        values["Physical / arm_joint_dev_sq"] = data["arm_joint_dev_rms_rad"].square()
        values["Physical / torso_joint_vel_sq"] = data["torso_joint_vel_rms_rps"].square()
        values["Physical / torso_joint_dev_sq"] = data["torso_joint_dev_rms_rad"].square()
    for tag, raw in (raw_rewards or {}).items():
        name = tag.split(" / ")[-1]
        if name in REWARD_WEIGHTS:
            values[f"Weighted / {name}"] = raw * effective_weight(cfg, name)
    means = torch.stack([value.float().mean() for value in values.values()]).cpu().tolist()
    return dict(zip(values, means))


def summarize_episode(data, dt):
    """Compute tracking, support, gait and effort metrics for a single trajectory."""
    td = data["touchdown"].astype(bool)
    lo = data["liftoff"].astype(bool)
    contact = data["contact"].astype(bool)
    support = contact.sum(axis=1)
    duration = len(contact) * dt
    events = td[td.any(axis=1)]
    sides = np.where(events.sum(axis=1) == 1, events.argmax(axis=1), -1)
    pairs = len(sides) - 1
    alternations = int(((sides[1:] != sides[:-1]) &
                        (sides[1:] >= 0) & (sides[:-1] >= 0)).sum())
    distance = data["speed_mps"].sum() * dt

    def mean(values):
        """Return the sample mean, or None for an empty event set."""
        return float(values.mean()) if len(values) else None

    def p95(values):
        """Return the 95th percentile, or None when no event occurred."""
        return float(np.percentile(values, 95)) if len(values) else None

    def rms(values):
        """Return the root mean square for available samples."""
        return float(np.sqrt(np.mean(values ** 2))) if len(values) else None

    row = {
        "failed": int(data["terminated"][-1]),
        "timeout": int(data["timeout"][-1]),
        "survival_s": duration,
        "velocity_rmse_mps": rms(np.linalg.norm(data["velocity_xy"] - data["command_xy"], axis=1)),
        **({"yaw_rate_rmse_rps": rms(data["yaw_rate_rps"] - data["command_yaw_rate_rps"]),
            "rel_yaw_momentum_rms": rms(data["rel_yaw_momentum"]),
            # Residual without the arm contribution: arms cancel legs when this exceeds the total.
            "rel_yaw_momentum_nonarm_rms": rms(data["rel_yaw_momentum"] - data["rel_yaw_momentum_arms"]),
            "arm_joint_dev_max_mean_rad": mean(data["arm_joint_dev_max_rad"]),
            "arm_joint_dev_rms_mean_rad": mean(data["arm_joint_dev_rms_rad"])}
           if "yaw_rate_rps" in data else {}),
        "tilt_rms_rad": rms(data["tilt_rad"]),
        "tilt_p95_rad": p95(data["tilt_rad"]),
        "root_height_mean_m": mean(data["root_height_m"]),
        "vertical_velocity_rms_mps": rms(data["vertical_velocity_mps"]),
        "single_support_ratio": float((support == 1).mean()),
        "double_support_ratio": float((support == 2).mean()),
        "flight_ratio": float((support == 0).mean()),
        "single_support_elapsed_p95_s": p95(data["single_support_s"][support == 1]),
        "alternation_ratio": alternations / pairs if pairs > 0 else None,
        "alternation_pairs": max(0, pairs),
        "arm_action_rate_rms_per_s": rms(np.sqrt(data["arm_action_rate_sq"][1:])),
        "leg_action_rate_rms_per_s": rms(np.sqrt(data["leg_action_rate_sq"][1:])),
        "stance_ankle_speed_rms_mps": rms(data["ankle_speed_mps"][contact]),
        "work_per_distance_jpm": float(data["power_w"].sum() * dt / distance) if distance > 0.01 else None,
    }
    for idx, side in enumerate(("left", "right")):
        swing = data["last_air_s"][:, idx][td[:, idx]]
        stance = data["last_stance_s"][:, idx][lo[:, idx]]
        row[f"{side}_touchdowns"] = len(swing)
        row[f"{side}_liftoffs"] = len(stance)
        row[f"{side}_cadence_hz"] = len(swing) / duration
        row[f"{side}_swing_s"] = mean(swing)
        row[f"{side}_swing_p95_s"] = p95(swing)
        row[f"{side}_stance_s"] = mean(stance)
        row[f"{side}_stance_p95_s"] = p95(stance)
    for key in ("cadence_hz", "swing_s", "stance_s"):
        left, right = row[f"left_{key}"], row[f"right_{key}"]
        row[f"{key}_asymmetry"] = (2 * abs(left - right) / (left + right)
                                    if left is not None and right is not None and left + right > 0 else None)
    left, right = row["left_cadence_hz"], row["right_cadence_hz"]
    balance = min(left, right) / max(left, right) if max(left, right) else 0.0
    row["gait_score"] = (0.5 * (row["alternation_ratio"] or 0.0)
                         + 0.25 * balance + 0.25 * min(min(left, right), 1.0))
    # Upper-body metrics exist only for traces recorded with the extended logger.
    if "shoulder_pitch_dev_rad" in data:
        row.update(summarize_upper_body(data))
    return row


def summarize_upper_body(data):
    """Measure shoulder swing amplitude, offset, coordination and arm/torso joint motion."""
    shoulder, hip = data["shoulder_pitch_dev_rad"], data["hip_pitch_dev_rad"]

    def spread(values):
        """Return the p95 - p05 range, which ignores brief spikes."""
        return float(np.percentile(values, 95) - np.percentile(values, 5)) if len(values) else None

    def rms(values):
        """Return the root mean square for available samples."""
        return float(np.sqrt(np.mean(np.square(values)))) if len(values) else None

    def corr(a, b):
        """Pearson correlation, missing when either signal is too short or nearly static."""
        if len(a) < MIN_CORRELATION_SAMPLES:
            return None
        if min(spread(a), spread(b)) < MIN_DYNAMIC_RANGE_RAD or a.std() == 0 or b.std() == 0:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    def mean_of(*values):
        """Average the available values, or None when all are missing."""
        values = [value for value in values if value is not None]
        return float(np.mean(values)) if values else None

    row = {}
    for idx, side in enumerate(("left", "right")):
        other = 1 - idx
        row[f"{side}_shoulder_pitch_range_rad"] = spread(shoulder[:, idx])
        row[f"{side}_shoulder_pitch_offset_rad"] = float(shoulder[:, idx].mean()) if len(shoulder) else None
        row[f"{side}_shoulder_pitch_vel_rms_rps"] = rms(data["shoulder_pitch_vel_rps"][:, idx])
        row[f"{side}_hip_pitch_range_rad"] = spread(hip[:, idx])
        row[f"{side}_hip_pitch_vel_rms_rps"] = rms(data["hip_pitch_vel_rps"][:, idx])
        row[f"{side}_shoulder_same_hip_pitch_corr"] = corr(shoulder[:, idx], hip[:, idx])
        row[f"{side}_shoulder_opposite_hip_pitch_corr"] = corr(shoulder[:, idx], hip[:, other])
        if "arm_other_dev_rms_rad" in data:
            row[f"{side}_arm_other_offset_rms_rad"] = rms(data["arm_other_dev_rms_rad"][:, idx])
            row[f"{side}_arm_other_vel_rms_rps"] = rms(data["arm_other_vel_rms_rps"][:, idx])
    row["shoulder_pitch_lr_corr"] = corr(shoulder[:, 0], shoulder[:, 1])
    row["shoulder_same_hip_pitch_corr"] = mean_of(row["left_shoulder_same_hip_pitch_corr"],
                                                  row["right_shoulder_same_hip_pitch_corr"])
    row["shoulder_opposite_hip_pitch_corr"] = mean_of(row["left_shoulder_opposite_hip_pitch_corr"],
                                                      row["right_shoulder_opposite_hip_pitch_corr"])
    # Time RMS of the per-step joint RMS equals the RMS over all joints and samples.
    for name, key in (("arm_joint_velocity_rms_rps", "arm_joint_vel_rms_rps"),
                      ("arm_joint_offset_rms_rad", "arm_joint_dev_rms_rad"),
                      ("torso_joint_velocity_rms_rps", "torso_joint_vel_rms_rps"),
                      ("torso_joint_offset_rms_rad", "torso_joint_dev_rms_rad")):
        row[name] = rms(data[key])
    row["waist_yaw_offset_rad"] = float(data["waist_yaw_dev_rad"].mean()) if len(shoulder) else None
    row["waist_yaw_range_rad"] = spread(data["waist_yaw_dev_rad"])
    row["waist_yaw_vel_rms_rps"] = rms(data["waist_yaw_vel_rps"])
    return row


def trajectory_frame(data, dt, env_id):
    """Flatten vector quantities into named CSV columns with time and environment IDs."""
    frame = {"env_id": np.full(len(data["contact"]), env_id),
             "time_s": (np.arange(len(data["contact"])) + 1) * dt}
    for key, value in data.items():
        if value.ndim == 1:
            frame[key] = value
        else:
            if key.endswith("_xy"):
                columns = ("x", "y")
            elif key == "root_pos_w":
                columns = ("x", "y", "z")
            elif key == "command_h":
                columns = ("vx", "vy", "wz")
            elif key == "push_delta_w":
                columns = ("vx", "vy", "vz", "wx", "wy", "wz")
            else:
                columns = ("left", "right")
            for idx, col in enumerate(columns):
                frame[f"{key}_{col}"] = value[:, idx]
    return pd.DataFrame(frame)

def save_play_plots(trace, episodes, output):
    """Plot command tracking, contact timing, action rate, and metric distributions."""
    output.mkdir(parents=True, exist_ok=True)
    time = trace["time_s"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, direction in zip(axes[0], ("x", "y")):
        ax.plot(time, trace[f"command_xy_{direction}"], "--", label="command")
        ax.plot(time, trace[f"velocity_xy_{direction}"], label="actual")
        ax.set_ylabel(f"Velocity {direction} (m/s)")
        ax.legend()
    axes[1, 0].plot(time, trace["command_yaw_rate_rps"], "--", label="command")
    axes[1, 0].plot(time, trace["yaw_rate_rps"], label="actual")
    axes[1, 0].set_ylabel("Yaw rate (rad/s)")
    axes[1, 0].legend()
    axes[1, 1].plot(time, trace["tilt_rad"])
    axes[1, 1].set_ylabel("Tilt (rad)")
    # Mark command transitions and applied pushes on the tracking timeline.
    changes = command_changes(trace)
    pushes = trace.filter(regex=r"^push_delta_w_").ne(0).any(axis=1).to_numpy()
    for ax in axes.ravel():
        for idx in changes:
            ax.axvline(time.iloc[idx], color="tab:green", linestyle="--", alpha=0.6)
        for idx in np.flatnonzero(pushes):
            ax.axvline(time.iloc[idx], color="tab:red", linestyle=":", alpha=0.8)
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / "tracking.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(12, 9))
    for idx, side in enumerate(("left", "right")):
        contact = trace[f"contact_{side}"].astype(float)
        axes[0].step(time, contact + 1.5 * idx, where="post", label=side)
        touchdown = trace[f"touchdown_{side}"].astype(bool)
        liftoff = trace[f"liftoff_{side}"].astype(bool)
        axes[1].scatter(time[touchdown], trace.loc[touchdown, f"last_air_s_{side}"],
                        label=f"{side} swing")
        axes[1].scatter(time[liftoff], trace.loc[liftoff, f"last_stance_s_{side}"],
                        marker="x", label=f"{side} stance")
        axes[2].plot(time, trace[f"ankle_speed_mps_{side}"].where(contact > 0), label=side)
    for ax, label in zip(axes, ("Contact", "Duration (s)", "Stance ankle speed (m/s)")):
        ax.set_ylabel(label)
        ax.set_xlabel("Time (s)")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / "gait.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3))
    for group in ("arm", "leg"):
        ax.plot(time, np.sqrt(trace[f"{group}_action_rate_sq"]), label=group)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Action rate (1/s)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "action_rate.png", dpi=150)
    plt.close(fig)

    if "shoulder_pitch_dev_rad_left" in trace:
        save_upper_body_plot(trace, output)

    keys = ["velocity_rmse_mps", "tilt_rms_rad", "gait_score", "survival_s"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, key in zip(axes.ravel(), keys):
        ax.hist(episodes[key].dropna(), bins=15)
        ax.set_title(key)
    fig.tight_layout()
    fig.savefig(output / "episode_distributions.png", dpi=150)
    plt.close(fig)

def save_upper_body_plot(trace, output):
    """Plot shoulder/hip pitch deviation, shoulder velocity and arm/torso joint motion."""
    time = trace["time_s"]
    fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
    for side, color in (("left", "tab:blue"), ("right", "tab:orange")):
        axes[0].plot(time, trace[f"shoulder_pitch_dev_rad_{side}"], color=color, label=f"{side} shoulder")
        axes[0].plot(time, trace[f"hip_pitch_dev_rad_{side}"], "--", color=color, alpha=0.6,
                     label=f"{side} hip")
        axes[1].plot(time, trace[f"shoulder_pitch_vel_rps_{side}"], color=color, label=f"{side} shoulder")
    axes[2].plot(time, trace["arm_joint_vel_rms_rps"], label="arm joint RMS")
    axes[2].plot(time, trace["torso_joint_vel_rms_rps"], label="torso joint RMS")
    axes[2].plot(time, trace["waist_yaw_vel_rps"], "--", label="waist yaw velocity")
    axes[3].plot(time, trace["waist_yaw_dev_rad"], label="waist yaw deviation")
    labels = ("Pitch deviation (rad)", "Shoulder pitch velocity (rad/s)",
              "Joint velocity (rad/s)", "Waist yaw deviation (rad)")
    # Mark command transitions so walking and standing windows are easy to separate.
    changes = command_changes(trace)
    for ax, label in zip(axes, labels):
        for idx in changes:
            ax.axvline(time.iloc[idx], color="tab:green", linestyle="--", alpha=0.6)
        ax.set_ylabel(label)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(output / "upper_body.png", dpi=150)
    plt.close(fig)


def command_changes(trace):
    """Indices where a new command starts, from the body-frame command when logged."""
    names = (["command_h_vx", "command_h_vy", "command_h_wz"] if "command_h_vx" in trace
             else ["command_world_xy_x", "command_world_xy_y"])
    command = trace[names].to_numpy()
    return np.flatnonzero((np.diff(command, axis=0) != 0).any(axis=1)) + 1


def command_mode(command):
    """Classify a (vx, vy[, wz]) command: stand, turn (in place), moving or backward."""
    linear = np.linalg.norm(command[:2]) >= 1e-6
    turning = len(command) > 2 and abs(command[2]) >= 1e-6
    if not linear:
        return "turn" if turning else "stand"
    return "backward" if command[0] < 0 else "moving"


def summarize_segments(data, dt, identity):
    """Split a trajectory at command changes and evaluate each task mode.

    Uses the body-frame command when logged: world xy rotates every step under yaw.
    """
    command = data["command_h"] if "command_h" in data else data["command_world_xy"]
    boundaries = np.flatnonzero((np.diff(command, axis=0) != 0).any(axis=1)) + 1
    segments = []
    for start, end in zip(np.r_[0, boundaries], np.r_[boundaries, len(command)]):
        part = {key: value[start:end] for key, value in data.items()}
        row = summarize_episode(part, dt)
        mode = command_mode(command[start])
        standing = mode == "stand"
        row.update(identity, mode=mode,
                   start_s=start * dt, end_s=end * dt,
                   command_vx=float(command[start, 0]), command_vy=float(command[start, 1]),
                   command_wz=float(command[start, 2]) if command.shape[1] > 2 else 0.0)
        row["vertical_velocity_rms_mps"] = float(
            np.sqrt(np.mean(part["vertical_velocity_mps"] ** 2)))
        if row["command_wz"] != 0.0 and "yaw_rate_rps" in part:
            # Achieved vs requested turning angle over the whole commanded window.
            requested = row["command_wz"] * (end - start) * dt
            achieved = float(part["yaw_rate_rps"].sum() * dt)
            row.update(yaw_requested_rad=requested, yaw_achieved_rad=achieved,
                       yaw_angle_ratio=achieved / requested)
        if standing:
            row["gait_score"] = None
            row["stand_speed_rms_mps"] = float(np.sqrt(np.mean(part["speed_mps"] ** 2)))
            row["stand_drift_m"] = float(np.linalg.norm(
                part["root_pos_w"][-1, :2] - part["root_pos_w"][0, :2]))
            row["stand_touchdowns"] = int(part["touchdown"].sum())
        segments.append(row)
    return segments


def summarize_recovery(data, dt, identity, scenario, criteria=None):
    """Measure transition and push recovery within their planned event windows."""
    speed_error = np.linalg.norm(data["velocity_xy"] - data["command_xy"], axis=1)
    criteria = criteria or {"velocity_error_mps": 0.2, "tilt_rad": 0.2, "hold_s": 0.5}
    good = ((speed_error <= criteria["velocity_error_mps"])
            & (data["tilt_rad"] <= criteria["tilt_rad"]))
    if "yaw_rate_rps" in data:
        # Zero yaw rate is also a target: a robot still turning has not recovered.
        yaw_error = np.abs(data["yaw_rate_rps"] - data["command_yaw_rate_rps"])
        good &= yaw_error <= criteria.get("yaw_rate_error_rps", 0.2)
    hold = max(1, round(criteria["hold_s"] / dt))
    planned = [("transition", round(c[0] / dt)) for c in scenario["commands"][1:]]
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
                        "command_vx", "command_vy", "command_wz"}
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


def save_wave_results(frames, output, wave_id, seed, scenarios, dt, recovery_criteria=None):
    """Save the first episode of each environment with raw traces, metrics, and plots."""
    data = {key: torch.stack([frame[key] for frame in frames]).cpu().numpy()
            for key in frames[0]}
    done = data["terminated"] | data["timeout"]
    if not done.any(axis=0).all():
        raise RuntimeError("Incomplete wave.")
    traces, episodes, segments, recovery = [], [], [], []
    for env_id, end in enumerate(done.argmax(axis=0)):
        episode = {key: value[:end + 1, env_id] for key, value in data.items()}
        if any(not np.isfinite(value).all() for value in episode.values()):
            raise RuntimeError("Non-finite evaluation trajectory.")
        identity = {"wave_id": wave_id, "env_id": env_id, "seed": seed,
                    "scenario": scenarios[env_id]["name"]}
        trace = trajectory_frame(episode, dt, env_id).assign(**identity)
        traces.append(trace)
        row = {**identity, **summarize_episode(episode, dt),
               # First step after reset: a launch (|Vz| > 0.5 m/s) flags a reset artifact.
               "first_step_vz_mps": float(episode["vertical_velocity_mps"][0]),
               "first_step_ankle_speed_mps": float(episode["ankle_speed_mps"][0].max()),
               "reset_artifact": int(abs(episode["vertical_velocity_mps"][0]) > 0.5)}
        # Gait score is selected from moving segments, not the combined episode.
        row.pop("gait_score")
        episodes.append(row)
        segments.extend(summarize_segments(episode, dt, identity))
        recovery.extend(summarize_recovery(episode, dt, identity, scenarios[env_id], recovery_criteria))
    folder = output / "waves" / f"{wave_id:02d}"
    folder.mkdir(parents=True, exist_ok=False)
    pd.concat(traces, ignore_index=True).to_csv(folder / "trajectory.csv", index=False)
    episode_df = pd.DataFrame(episodes)
    episode_df.to_csv(folder / "episodes.csv", index=False)
    pd.DataFrame(segments).to_csv(folder / "segments.csv", index=False)
    recovery_columns = ["wave_id", "env_id", "seed", "scenario", "event", "event_s",
                        "executed", "recovered", "planned_success", "recovery_s", "peak_error_mps", "peak_tilt_rad"]
    pd.DataFrame(recovery, columns=recovery_columns).to_csv(folder / "recovery.csv", index=False)
    # Keep a plot for each view.
    for env_id, trace in enumerate(traces):
        plot_rows = pd.DataFrame([row for row in segments if row["env_id"] == env_id])
        save_play_plots(trace, plot_rows, output / "plots" / f"wave_{wave_id:02d}" / f"env_{env_id}")
    write_play_summary(output)
