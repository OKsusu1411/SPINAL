"""Limb pose commands for G1-spinal: joint-space random walk mapped to pelvis-frame poses by FK."""
from __future__ import annotations

import torch
import pytorch_kinematics as pk

from isaaclab.assets import Articulation
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_matrix, quat_unique

from lib.assets.robots.G1.G1_23dof import G1_ASSET


@configclass
class LimbPoseCommandCfg():
    """Random-walk joint target q_start; the command is FK(q_start) in the pelvis frame."""

    num_envs: int = 1
    """Number of environments (set by the env)."""

    step_dt: float = 0.02
    """Policy step in seconds (set by the env)."""

    resampling_time_range: tuple[float, float] = (2.0, 3.0)
    """Hold time of one command (s). Fixed value when its curriculum is commented out."""

    command_speed_limit: float = 0.3
    """Max per-joint change of q_start at one resample (rad). Fixed value when its curriculum is commented out."""

    command_range_ratio: float = 1.0
    """Fraction of the default-to-soft-limit margin that q_start may use."""

    narrow_joint_step_ratio: float = 0.5
    """Extra cap for narrow joints: per-joint step <= this ratio x the joint's command range."""

    urdf_path: str = G1_ASSET["urdf_path"]
    """URDF for the FK chain (root link = pelvis)."""

    body_names: list[str] = ["left_wrist_roll_rubber_hand", "right_wrist_roll_rubber_hand",
                             "left_elbow_link", "right_elbow_link",
                             "left_ankle_roll_link", "right_ankle_roll_link"]
    """Tracked links in command order: hand L/R, elbow L/R, foot L/R."""


class LimbPoseCommand():
    """Pelvis-frame limb pose command.

    command (34) = hand pos (2x3), hand quat (2x4), elbow pos (2x3), foot pos (2x3), foot quat (2x4).
    q_start starts at the default pose and random-walks at every resample; overflow past a bound is reflected back.
    """

    def __init__(self, cfg: LimbPoseCommandCfg, robot: Articulation, device: torch.device | str):
        self.cfg = cfg
        self.robot = robot
        self.device = device
        self.num_envs = self.cfg.num_envs
        self.body_names = self.cfg.body_names

        # FK chain rooted at the pelvis; pk joint order differs from the sim joint order
        with open(self.cfg.urdf_path, "rb") as f:
            self.chain = pk.build_chain_from_urdf(f.read()).to(dtype=torch.float32, device=self.device)
        self.pk_joint_ids = [self.robot.joint_names.index(name) for name in self.chain.get_joint_parameter_names()]

        # Command range: default -/+ ratio x margin to the soft limits
        self.q_default = self.robot.data.default_joint_pos.clone()
        soft_limits = self.robot.data.soft_joint_pos_limits
        self.q_low = self.q_default - self.cfg.command_range_ratio * (self.q_default - soft_limits[..., 0])
        self.q_high = self.q_default + self.cfg.command_range_ratio * (soft_limits[..., 1] - self.q_default)

        # buffers
        self.q_start = self.q_default.clone()
        self.pos_b = torch.zeros(self.num_envs, 6, 3, device=self.device)
        self.quat_b = torch.zeros(self.num_envs, 6, 4, device=self.device)
        self.time_left = torch.zeros(self.num_envs, device=self.device)
        self.command_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # initial sample for all envs
        self.reset()

    @property
    def command(self) -> torch.Tensor:
        """(num_envs, 34): pelvis-frame limb pose command."""
        return torch.cat([self.pos_b[:, 0:2].flatten(1), self.quat_b[:, 0:2].flatten(1),
                          self.pos_b[:, 2:4].flatten(1),
                          self.pos_b[:, 4:6].flatten(1), self.quat_b[:, 4:6].flatten(1)], dim=-1)

    def reset(self, env_ids: torch.Tensor | None = None):
        """Restart q_start from the default pose for the given envs."""
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        self.q_start[env_ids] = self.q_default[env_ids]
        self.pos_b[env_ids], self.quat_b[env_ids] = self.forward_kinematics(self.q_start[env_ids])
        self.time_left[env_ids] = torch.empty(len(env_ids), device=self.device).uniform_(*self.cfg.resampling_time_range)
        self.command_counter[env_ids] = 0

    def update(self):
        """Call this once per env-step."""
        self.time_left -= self.cfg.step_dt
        resample_ids = (self.time_left <= 0.0).nonzero(as_tuple=False).flatten()
        if resample_ids.numel() > 0:
            self._resample(resample_ids)

    def _resample(self, env_ids: torch.Tensor):
        low, high = self.q_low[env_ids], self.q_high[env_ids]
        # Narrow joints (e.g. ankle roll) get a smaller step than command_speed_limit
        step_limit = torch.clamp(self.cfg.narrow_joint_step_ratio * (high - low), max=self.cfg.command_speed_limit)
        q = self.q_start[env_ids] + (2.0 * torch.rand_like(low) - 1.0) * step_limit
        # Reflect the overflow back inside the range (step <= half the range, so one reflection is enough)
        q = torch.where(q > high, 2.0 * high - q, q)
        q = torch.where(q < low, 2.0 * low - q, q)
        self.q_start[env_ids] = q
        self.pos_b[env_ids], self.quat_b[env_ids] = self.forward_kinematics(q)
        self.time_left[env_ids] = torch.empty(len(env_ids), device=self.device).uniform_(*self.cfg.resampling_time_range)
        self.command_counter[env_ids] += 1

    def forward_kinematics(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pelvis-frame positions (N, 6, 3) and unique quaternions (N, 6, 4) of the tracked links for sim-order q."""
        frames = self.chain.forward_kinematics(q[:, self.pk_joint_ids])
        matrix = torch.stack([frames[name].get_matrix() for name in self.body_names], dim=1)  # (N, 6, 4, 4)
        return matrix[..., :3, 3], quat_unique(quat_from_matrix(matrix[..., :3, :3]))
