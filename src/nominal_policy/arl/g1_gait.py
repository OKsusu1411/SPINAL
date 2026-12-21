"""G1-gait ARL evaluation adapter: scheduled commands, timed pushes, and mosaic rendering."""
import numpy as np
import torch

from isaaclab.utils.math import quat_apply
from nominal_policy.envs.G1.G1_gait.G1_gait_env import G1GaitEnv


def scenario(name, vx=0.0, vy=0.0, transitions=(), pushes=()):
    """Build a reproducible command schedule and timed disturbance description.

    Commands are world-frame (vx, vy) in m/s; evaluation resets with yaw 0, so they
    equal the initial body-frame commands.
    """
    return {"name": name,
            "commands": [[0.0, vx, vy], *[list(item) for item in transitions]],
            "pushes": [[t, list(delta)] for t, delta in pushes]}


# Push tuples: (episode time in seconds, body-frame delta velocity [vx, vy, vz, wx, wy, wz]).
DEFAULT_WAVES = [
    [
        scenario("stand"),
        scenario("slow", 0.4),
        scenario("normal", 0.8),
        scenario("fast", 1.2),
    ],
    [
        scenario("forward_left", 0.8, 0.5),
        scenario("forward_right", 0.8, -0.5),
        scenario("stand_to_walk", transitions=((3.0, 0.8, 0.0),)),
        scenario("walk_to_stand", 0.8, transitions=((6.0, 0.0, 0.0),)),
    ],
    [
        scenario("stand_forward_push", pushes=((4.0, (0.4, 0, 0, 0, 0, 0)),)),
        scenario("normal_lateral_push", 0.8, pushes=((5.0, (0, 0.5, 0, 0, 0, 0)),)),
        scenario("fast_backward_push", 1.2, pushes=((6.0, (-0.5, 0, 0, 0, 0, 0)),)),
        scenario("slow_roll_push", 0.4, pushes=((4.5, (0, 0, 0, 1.5, 0, 0)),)),
    ],
    [
        scenario("normal", 0.8),
        scenario("fast", 1.2),
        scenario("forward_left", 0.8, 0.5),
        scenario("forward_right", 0.8, -0.5),
    ],
    [
        scenario("stand_lateral_push", pushes=((5.0, (0, -0.4, 0, 0, 0, 0)),)),
        scenario("normal_combined_push", 0.8, pushes=((4.0, (0.3, 0, 0, 1.0, 0, 0)),)),
        scenario("start_stop_pitch_push", transitions=((3.0, 0.8, 0.0), (7.0, 0.0, 0.0)),
                 pushes=((5.0, (0, 0, 0, 0, 2.0, 0)),)),
        scenario("diagonal_lateral_push", 0.8, 0.5,
                 pushes=((6.0, (0, -0.5, 0, 0, 0, 0)),)),
    ],
    [
        scenario("slow_backward_push", 0.4, pushes=((4.0, (-0.5, 0, 0, 0, 0, 0)),)),
        scenario("fast_lateral_push", 1.2, pushes=((5.0, (0, 0.5, 0, 0, 0, 0)),)),
        scenario("walk_to_stand_push", 0.8, transitions=((3.0, 0.0, 0.0),),
                 pushes=((5.0, (0, 0.4, 0, 0, 0, 0)),)),
        scenario("stand_to_walk_push", transitions=((3.0, 0.8, 0.0),),
                 pushes=((5.0, (0, 0, 0, 0, -1.5, 0)),)),
    ],
    [
        scenario("stand"),
        scenario("normal", 0.8),
        scenario("forward_left", 0.8, 0.5),
        scenario("fast_backward_push", 1.2, pushes=((6.0, (-0.5, 0, 0, 0, 0, 0)),)),
    ],
    [
        scenario("normal", 0.8),
        scenario("stand_lateral_push", pushes=((5.0, (0, -0.4, 0, 0, 0, 0)),)),
        scenario("forward_right", 0.8, -0.5),
        scenario("walk_to_stand", 0.8, transitions=((6.0, 0.0, 0.0),)),
    ],
]


class G1GaitARLEnv(G1GaitEnv):
    """G1GaitEnv that follows a fixed per-env evaluation schedule instead of random commands."""

    # Extra render passes per view; the RGB annotator can lag one frame behind a camera move.
    arl_render_passes = 2
    # No schedule until configure_wave(); hooks fall back to the base behavior.
    arl_commands = None

    def __init__(self, cfg, render_mode=None, **kwargs):
        """Require pre-reset metrics and prepare batched evaluation environment IDs."""
        if not cfg.collect_arl_metrics:
            raise ValueError("G1GaitARLEnv requires cfg.collect_arl_metrics=True.")
        super().__init__(cfg, render_mode, **kwargs)
        self.arl_env_ids = torch.arange(self.num_envs, device=self.device)

    def configure_wave(self, scenarios):
        """Compile each environment's commands and pushes into batched schedule tensors."""
        if len(scenarios) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} scenarios, got {len(scenarios)}.")
        horizon = self.max_episode_length
        commands = torch.zeros((self.num_envs, horizon, 3), device=self.device)
        pushes = torch.zeros((self.num_envs, horizon, 6), device=self.device)
        # Compile the scenario table once before simulation (no per-step Python loops).
        for env_id, case in enumerate(scenarios):
            for seconds, vx, vy in sorted(case["commands"]):
                step = round(seconds / self.step_dt)
                if not 0 <= step < horizon:
                    raise ValueError("Command change outside evaluation episode.")
                commands[env_id, step:, :2] = commands.new_tensor([vx, vy])
            for seconds, delta in case["pushes"]:
                step = round(seconds / self.step_dt)
                if not 0 <= step < horizon:
                    raise ValueError("Push outside evaluation episode.")
                pushes[env_id, step] = pushes.new_tensor(delta)
        self.arl_commands = commands
        self.arl_pushes = pushes
        # Only the first episode of each env receives pushes; later auto-reset episodes are unscored.
        self.arl_active = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.arl_push_delta_w = torch.zeros((self.num_envs, 6), device=self.device)

    def _schedule_index(self):
        """Return each env's current policy step, clamped to the schedule horizon."""
        return self.episode_length_buf.clamp(max=self.max_episode_length - 1)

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

    def _get_dones(self):
        """Attach applied pushes to the pre-reset snapshot and retire envs after one episode."""
        terminated, timeout = super()._get_dones()
        if self.arl_commands is not None:
            self.extras["arl_metrics"]["push_delta_w"] = self.arl_push_delta_w.clone()
            self.arl_active &= ~(terminated | timeout)
        return terminated, timeout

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

    def close(self):
        """Disable asset tracking before base cleanup removes the scene."""
        controller = getattr(self, "viewport_camera_controller", None)
        if controller is not None and not self._is_closed:
            controller.update_view_to_world()
        super().close()
