from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from lib.utils.plot_utils import PNGSavePlotter


class GaitPhasePlotter(PNGSavePlotter):
    KEYS = (
        "command_xy", "velocity_xy", "heading_error_deg", "root_height_m",
        "target_height_m", "tilt_deg", "vertical_velocity_mps",
        "arm_offset_rad", "leg_offset_rad", "contact", "foot_force_bw",
        "ankle_pos_m", "ankle_speed_mps", "touchdown", "liftoff",
        "last_air_time_s", "last_contact_time_s", "phase", "terminated", "timeout",
    )

    def __init__(self, env, plot_cfg, plot_dir=None):
        super().__init__(env, plot_cfg, plot_dir)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.plot_dir = str(Path(self.plot_dir) / f"gait_eval_{stamp}")
        robot = env._unwrapped._robot
        self.joint_names = {
            "arm": [robot.joint_names[i] for i in env._unwrapped.total_arm_joint_ids],
            "leg": [robot.joint_names[i] for i in env._unwrapped.total_leg_joint_ids],
        }

    def _build_time_axis(self, n_frames):
        return (np.arange(n_frames) + 1) * self.dt

    def derive(self, data):
        n = len(data["phase"])
        derived = {}
        for group in ("arm", "leg"):
            rate = np.full(n, np.nan)
            acceleration = np.full(n, np.nan)
            for start, end in self.episode_ranges:
                q = data[f"{group}_offset_rad"][start:end + 1]
                rate[start + 1:end + 1] = np.sqrt(np.mean(np.diff(q, axis=0)**2, axis=1)) / self.dt
                acceleration[start + 2:end + 1] = np.sqrt(np.mean(np.diff(q, n=2, axis=0)**2, axis=1)) / self.dt**2
            derived[f"{group}_rate"] = rate
            derived[f"{group}_acceleration"] = acceleration

        for key in ("stance", "swing", "stride_period", "stride_length"):
            derived[key] = np.full((n, 2), np.nan)
        for start, end in self.episode_ranges:
            segment = slice(start, end + 1)
            for foot in range(2):
                td = np.flatnonzero(data["touchdown"][segment, foot]) + start
                lo = np.flatnonzero(data["liftoff"][segment, foot]) + start
                complete_td = td[np.searchsorted(lo, td, side="left") > 0]
                complete_lo = lo[np.searchsorted(td, lo, side="left") > 0]
                derived["swing"][complete_td, foot] = data["last_air_time_s"][complete_td, foot]
                derived["stance"][complete_lo, foot] = data["last_contact_time_s"][complete_lo, foot]
                derived["stride_period"][td[1:], foot] = np.diff(td) * self.dt
                pos = data["ankle_pos_m"][td, foot, :2]
                derived["stride_length"][td[1:], foot] = np.linalg.norm(np.diff(pos, axis=0), axis=1)

        c = data["contact"].astype(bool)
        derived["stance_speed"] = np.where(c, data["ankle_speed_mps"], np.nan)
        sign = np.sign(np.sin(2 * np.pi * data["phase"]))
        sign[np.isclose(np.sin(2 * np.pi * data["phase"]), 0, atol=1e-6)] = 0
        derived["expected_support"] = sign
        derived["phase_match"] = np.where(sign != 0, c[:, 1].astype(int) - c[:, 0].astype(int) == sign, np.nan)
        return derived

    @staticmethod
    def statistic(x, operation=np.mean):
        values = np.asarray(x)
        values = values[np.isfinite(values)]
        return float(operation(values)) if len(values) else np.nan

    def summarize(self, data, derived, segment, label):
        def rms(x):
            return self.statistic(x, lambda y: np.sqrt(np.mean(y**2)))

        c = data["contact"][segment].astype(bool)
        delta = data["velocity_xy"][segment] - data["command_xy"][segment]
        failed = data["terminated"][segment].astype(bool)
        completed = failed | data["timeout"][segment].astype(bool)
        duration = len(c) * self.dt
        row = {
            "episode": label,
            "duration_s": duration,
            "failed_episodes": int(np.count_nonzero(failed)),
            "completed_episodes": int(np.count_nonzero(completed)),
            "failure_rate_pct": 100 * np.count_nonzero(failed) / np.count_nonzero(completed) if completed.any() else np.nan,
            "velocity_rmse_mps": rms(np.linalg.norm(delta, axis=1)),
            "heading_rmse_deg": rms(data["heading_error_deg"][segment]),
            "height_rmse_m": rms(data["root_height_m"][segment] - data["target_height_m"][segment]),
            "tilt_rms_deg": rms(data["tilt_deg"][segment]),
            "vertical_velocity_rms_mps": rms(data["vertical_velocity_mps"][segment]),
            "cadence_steps_min": 60 * np.count_nonzero(data["touchdown"][segment]) / duration,
            "single_support_pct": 100 * np.mean(c.sum(axis=1) == 1),
            "double_support_pct": 100 * np.mean(c.sum(axis=1) == 2),
            "flight_pct": 100 * np.mean(c.sum(axis=1) == 0),
            "phase_match_pct": 100 * self.statistic(derived["phase_match"][segment]),
        }
        for group in ("arm", "leg"):
            rate = derived[f"{group}_rate"][segment]
            row[f"{group}_rate_rms_rad_s"] = rms(rate)
            row[f"{group}_rate_p95_rad_s"] = self.statistic(rate, lambda x: np.percentile(x, 95))
            row[f"{group}_acceleration_rms_rad_s2"] = rms(derived[f"{group}_acceleration"][segment])
        for f, name in enumerate(("left", "right")):
            row[f"{name}_duty_pct"] = 100 * np.mean(c[:, f])
            row[f"{name}_stance_s"] = self.statistic(derived["stance"][segment, f])
            row[f"{name}_swing_s"] = self.statistic(derived["swing"][segment, f])
            row[f"{name}_stride_period_s"] = self.statistic(derived["stride_period"][segment, f])
            row[f"{name}_stride_length_m"] = self.statistic(derived["stride_length"][segment, f])
            row[f"{name}_stance_speed_rms_mps"] = rms(derived["stance_speed"][segment, f])
            row[f"{name}_force_p95_bw"] = self.statistic(data["foot_force_bw"][segment, f], lambda x: np.percentile(x, 95))
        for name in ("stance", "swing"):
            left, right = row[f"left_{name}_s"], row[f"right_{name}_s"]
            row[f"{name}_asymmetry_pct"] = 200 * abs(left - right) / (left + right) if left + right > 0 else np.nan
        return row

    def save(self):
        import pandas as pd

        self._finalize_open_episode()
        if not self.num_frames():
            return
        data = {key: np.asarray(values) for key, values in self.buffer.items()}
        derived = self.derive(data)
        t = self._build_time_axis(len(data["phase"]))
        path = Path(self.plot_dir)
        path.mkdir(parents=True, exist_ok=True)

        def line(ax, y, label, **kwargs):
            color = kwargs.pop("color", None)
            for i, (start, end) in enumerate(self.episode_ranges):
                artist, = ax.plot(t[start:end+1], y[start:end+1],
                                  label=label if i == 0 else None, color=color, **kwargs)
                color = artist.get_color()

        def finish(fig, axes, filename):
            for ax in np.ravel(axes):
                for _, end in self.episode_ranges[:-1]:
                    ax.axvline(t[end], color="0.5", ls="--", lw=0.8)
                ax.set_xlabel("Time (s)")
                ax.set_xlim(0, t[-1])
                ax.grid(True, alpha=0.25)
                handles, labels = ax.get_legend_handles_labels()
                if handles:
                    ax.legend()
            fig.tight_layout()
            fig.savefig(path / filename, dpi=150)
            plt.close(fig)

        fig, axes = plt.subplots(3, 2, figsize=(13, 9))
        for i, axis in enumerate(("x", "y")):
            line(axes[0, i], data["command_xy"][:, i], "Command", ls="--")
            line(axes[0, i], data["velocity_xy"][:, i], "Actual")
            axes[0, i].set_ylabel(f"Yaw-frame v{axis} (m/s)")
        line(axes[1, 0], data["heading_error_deg"], "Heading error")
        axes[1, 0].set_ylabel("Heading error (deg)")
        line(axes[1, 1], data["root_height_m"], "Height")
        line(axes[1, 1], data["target_height_m"], "Target", ls="--")
        axes[1, 1].set_ylabel("Root height (m)")
        line(axes[2, 0], data["tilt_deg"], "Tilt")
        axes[2, 0].set_ylabel("Tilt (deg)")
        line(axes[2, 1], data["vertical_velocity_mps"], "Actual")
        axes[2, 1].set_ylabel("Vertical velocity (m/s)")
        finish(fig, axes, "tracking.png")

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        for i, group in enumerate(("arm", "leg")):
            offset = data[f"{group}_offset_rad"]
            maximum = max(float(np.max(np.abs(offset))), 1e-6)
            image = axes[0, i].imshow(offset.T, aspect="auto", interpolation="nearest",
                                      extent=(0, t[-1], len(self.joint_names[group])-0.5, -0.5),
                                      cmap="coolwarm", vmin=-maximum, vmax=maximum)
            axes[0, i].set_yticks(range(len(self.joint_names[group])), self.joint_names[group])
            axes[0, i].set_title(f"{group} target offset (rad)")
            fig.colorbar(image, ax=axes[0, i])
            line(axes[1, 0], derived[f"{group}_rate"], group)
            line(axes[1, 1], derived[f"{group}_acceleration"], group)
        axes[1, 0].set_ylabel("Target rate RMS (rad/s)")
        axes[1, 1].set_ylabel("Target acceleration RMS (rad/s²)")
        finish(fig, axes, "action.png")

        fig, axes = plt.subplots(3, 2, figsize=(14, 10))
        sign = derived["expected_support"]
        raster = np.vstack((sign == -1, sign == 1, data["contact"][:, 0], data["contact"][:, 1]))
        axes[0, 0].imshow(raster, aspect="auto", interpolation="nearest",
                           extent=(0, t[-1], 3.5, -0.5), cmap="Blues", vmin=0, vmax=1)
        axes[0, 0].set_yticks(range(4), ["Target L", "Target R", "Actual L", "Actual R"])
        for f, name in enumerate(("Left", "Right")):
            line(axes[0, 1], data["foot_force_bw"][:, f], name)
            line(axes[1, 0], data["ankle_pos_m"][:, f, 2], name)
            line(axes[1, 1], derived["stance_speed"][:, f], name)
            color = ("tab:blue", "tab:orange")[f]
            for key, marker in (("stance", "o"), ("swing", "x")):
                axes[2, 0].scatter(t, derived[key][:, f], label=f"{name} {key}",
                                   color=color, marker=marker, s=14)
            axes[2, 1].scatter(t, derived["stride_length"][:, f], label=name, color=color, s=14)
        axes[0, 1].set_ylabel("Vertical foot force (BW)")
        axes[1, 0].set_ylabel("Ankle height (m)")
        axes[1, 1].set_ylabel("Stance ankle speed (m/s)")
        axes[2, 0].set_ylabel("Contact / swing duration (s)")
        axes[2, 1].set_ylabel("Stride length (m)")
        finish(fig, axes, "gait.png")

        rows = [self.summarize(data, derived, slice(None), "all")]
        rows.extend(self.summarize(data, derived, slice(start, end + 1), i)
                    for i, (start, end) in enumerate(self.episode_ranges))
        pd.DataFrame(rows).to_csv(path / "metrics.csv", index=False)
        self.save_excel("trajectory.xlsx")
        print(pd.Series(rows[0]).to_string())
        print(f"Gait evaluation saved to {path}", flush=True)
