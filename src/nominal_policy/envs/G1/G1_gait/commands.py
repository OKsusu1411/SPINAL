"""Body-frame velocity commands for G1-gait: stand, turn, forward and backward modes."""
from __future__ import annotations

import torch

from isaaclab.utils import configclass

from lib.domain_randomizer.commander import UniformVelocityCommand, UniformVelocityCommandCfg


@configclass
class BodyVelocityCommandCfg(UniformVelocityCommandCfg):
    """Explicit command-mode mixture; the remaining probability is forward straight."""

    prob_turn_envs: float = 0.0
    """Turn in place (zero linear velocity, nonzero yaw rate)."""

    prob_backward_envs: float = 0.0
    """Backward straight."""

    prob_backward_arc_envs: float = 0.0
    """Backward with a yaw rate."""

    prob_forward_arc_envs: float = 0.0
    """Forward with a yaw rate."""

    lin_vel_x_backward: tuple[float, float] = (-0.7, -0.3)
    """Backward speed range (m/s, negative); backward lateral speed is zero."""

    yaw_rate_abs: tuple[float, float] = (0.3, 0.8)
    """Yaw-rate magnitude (rad/s); the sign is random."""

    arc_speed_max: float = 1.0
    """Planar speed cap (m/s) for commands with a yaw rate."""


class BodyVelocityCommand(UniformVelocityCommand):
    """Command (vx, vy, wz) held constant in the robot yaw frame within a command segment.

    Invariants:
    - vel_command_b is the raw command; it changes only at resampling or set_command().
    - command_b == command_yaw == command_h == vel_command_b (no heading target, no feedback).
    - command_w is the world-frame view at the current robot yaw (logging/visualization only).
    """

    @property
    def command_b(self) -> torch.Tensor:
        """(num_envs, 3): observed command, identical to the raw body-frame command."""
        return self.vel_command_b

    @property
    def command_yaw(self) -> torch.Tensor:
        """(num_envs, 3): tracking target in the robot yaw frame (same values as command_b)."""
        return self.vel_command_b

    @property
    def command_h(self) -> torch.Tensor:
        """(num_envs, 3): raw command intent (kept for the env/metric interface)."""
        return self.vel_command_b

    @property
    def command_w(self) -> torch.Tensor:
        """(num_envs, 3): linear command rotated by the current robot yaw, plus the yaw rate."""
        psi = self.robot.data.heading_w
        cos, sin = torch.cos(psi), torch.sin(psi)
        vx, vy = self.vel_command_b[:, 0], self.vel_command_b[:, 1]
        self.vel_command_w[:, 0] = cos * vx - sin * vy
        self.vel_command_w[:, 1] = sin * vx + cos * vy
        self.vel_command_w[:, 2] = self.vel_command_b[:, 2]
        return self.vel_command_w

    def set_command(self, env_ids: torch.Tensor, command: torch.Tensor):
        """Start (vx, vy, wz) in the robot yaw frame for the given environments."""
        self.vel_command_b[env_ids] = command
        self.is_standing_env[env_ids] = command.abs().amax(dim=-1) < 1e-6

    def _resample(self, env_ids: torch.Tensor):
        if env_ids.numel() == 0:
            return
        cfg = self.cfg
        r = torch.empty(env_ids.numel(), device=self.device)
        self.time_left[env_ids] = r.uniform_(*cfg.resampling_time_range)
        # Mode: 0 stand, 1 turn, 2 backward, 3 backward arc, 4 forward arc, 5 forward.
        edges = torch.tensor([cfg.prob_standing_envs, cfg.prob_turn_envs, cfg.prob_backward_envs,
                              cfg.prob_backward_arc_envs, cfg.prob_forward_arc_envs],
                             device=self.device).cumsum(0)
        mode = torch.bucketize(r.uniform_(0.0, 1.0), edges, right=True)
        vx = r.uniform_(*cfg.ranges.lin_vel_x).clone()
        vy = r.uniform_(*cfg.ranges.lin_vel_y).clone()
        backward = (mode == 2) | (mode == 3)
        vx = torch.where(backward, r.uniform_(*cfg.lin_vel_x_backward), vx)
        vy = torch.where(backward, torch.zeros_like(vy), vy)
        still = mode <= 1
        vx, vy = vx * ~still, vy * ~still
        yaw = (mode == 1) | (mode == 3) | (mode == 4)
        # Cap the planar speed of arcs (lateral acceleration v * w).
        speed = torch.sqrt(vx.square() + vy.square()).clamp(min=1e-6)
        scale = torch.where(yaw, (cfg.arc_speed_max / speed).clamp(max=1.0), torch.ones_like(speed))
        vx, vy = vx * scale, vy * scale
        sign = torch.where(r.uniform_(0.0, 1.0) < 0.5, -1.0, 1.0)
        wz = torch.where(yaw, sign * r.uniform_(*cfg.yaw_rate_abs), torch.zeros_like(vx))
        self.is_heading_env[env_ids] = False
        self.set_command(env_ids, torch.stack([vx, vy, wz], dim=-1))
        self.command_counter[env_ids] += 1

    def _post_process(self):
        # Body-frame commands need no per-step integration.
        pass
