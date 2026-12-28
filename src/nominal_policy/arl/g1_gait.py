"""G1-gait ARL evaluation adapter: scheduled commands, timed pushes, and mosaic rendering."""
import numpy as np
import torch

from isaaclab.utils.math import quat_apply
from nominal_policy.envs.G1.G1_gait.G1_gait_env import G1GaitEnv


def scenario(name, vx=0.0, vy=0.0, wz=0.0, transitions=(), pushes=()):
    """Build a reproducible command schedule and timed disturbance description.

    Commands are (time_s, vx, vy, yaw_rate) in the robot yaw (body) frame, exactly like
    training. Transitions may omit the yaw rate (0).
    """
    return {"name": name,
            "commands": [[0.0, vx, vy, wz], *[[*item, 0.0][:4] for item in transitions]],
            "pushes": [[t, list(delta)] for t, delta in pushes]}


# Protocol v5: one scenario per environment, one episode each, a single reset per process.
# Push tuples: (episode time in seconds, body-frame delta velocity [vx, vy, vz, wx, wy, wz]).
EVAL_SCENARIOS = [
    scenario("stand"),
    scenario("slow_roll_push", 0.4, pushes=((4.5, (0, 0, 0, 1.5, 0, 0)),)),
    scenario("normal", 0.8),
    scenario("fast", 1.2),
    scenario("diagonal_left", 0.6, 0.3),
    scenario("backward", -0.5),
    scenario("backward_to_forward", -0.6, transitions=((5.0, 0.6, 0.0),)),
    scenario("start_stop_pitch_push", transitions=((3.0, 0.8, 0.0), (7.0, 0.0, 0.0)),
             pushes=((5.0, (0, 0, 0, 0, 2.0, 0)),)),
    scenario("walk_to_stand_push", 0.8, transitions=((3.0, 0.0, 0.0),),
             pushes=((5.0, (0, 0.4, 0, 0, 0, 0)),)),
    scenario("turn_left_in_place", wz=0.6),
    scenario("stand_turn_stand", transitions=((3.0, 0.0, 0.0, 0.6), (7.0, 0.0, 0.0, 0.0))),
    scenario("walk_turn_reverse", 0.6, wz=-0.5, transitions=((5.0, 0.6, 0.0, 0.5),)),
    scenario("backward_turn_reverse", -0.5, wz=0.4, transitions=((5.0, -0.5, 0.0, -0.4),)),
    scenario("normal_lateral_push", 0.8, pushes=((5.0, (0, 0.5, 0, 0, 0, 0)),)),
    scenario("fast_backward_push", 1.2, pushes=((6.0, (-0.5, 0, 0, 0, 0, 0)),)),
    scenario("walk_turn_yaw_push", 0.8, wz=0.5, pushes=((5.0, (0, 0, 0, 0, 0, 1.0)),)),
]
# Mosaic layout of the evaluation video (rows x columns, env ids row-major).
MOSAIC_GRID = (4, 4)


class G1GaitARLEnv(G1GaitEnv):
    """G1GaitEnv that follows a fixed per-env evaluation schedule instead of random commands."""

    # Extra render passes per view; the RGB annotator can lag one frame behind a camera move.
    arl_render_passes = 2
    # No schedule until configure_scenarios(); hooks fall back to the base behavior.
    arl_commands = None

    def __init__(self, cfg, render_mode=None, **kwargs):
        """Require pre-reset metrics and prepare batched evaluation environment IDs."""
        if not cfg.collect_arl_metrics:
            raise ValueError("G1GaitARLEnv requires cfg.collect_arl_metrics=True.")
        super().__init__(cfg, render_mode, **kwargs)
        self.arl_env_ids = torch.arange(self.num_envs, device=self.device)

    def configure_scenarios(self, scenarios):
        """Compile each environment's commands and pushes into batched schedule tensors."""
        if len(scenarios) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} scenarios, got {len(scenarios)}.")
        horizon = self.max_episode_length
        commands = torch.zeros((self.num_envs, horizon, 3), device=self.device)
        starts = torch.zeros((self.num_envs, horizon), dtype=torch.bool, device=self.device)
        pushes = torch.zeros((self.num_envs, horizon, 6), device=self.device)
        # Compile the scenario table once before simulation (no per-step Python loops).
        for env_id, case in enumerate(scenarios):
            for seconds, vx, vy, wz in sorted(case["commands"]):
                step = round(seconds / self.step_dt)
                if not 0 <= step < horizon:
                    raise ValueError("Command change outside evaluation episode.")
                commands[env_id, step:] = commands.new_tensor([vx, vy, wz])
                starts[env_id, step] = True
            for seconds, delta in case["pushes"]:
                step = round(seconds / self.step_dt)
                if not 0 <= step < horizon:
                    raise ValueError("Push outside evaluation episode.")
                pushes[env_id, step] = pushes.new_tensor(delta)
        self.arl_commands = commands
        self.arl_command_starts = starts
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
        any random resample; the base hook then publishes it to observations and rewards.
        """
        if self.arl_commands is not None:
            index = self._schedule_index()
            # Start scheduled body-frame commands through the training commander.
            ids = self.arl_command_starts[self.arl_env_ids, index].nonzero().flatten()
            if ids.numel():
                self.commands.set_command(ids, self.arl_commands[ids, index[ids]])
            # Random resampling is disabled during evaluation.
            self.commands.time_left.fill_(1.0e9)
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
        """Render a synchronized mosaic of all views, env ids row-major (MOSAIC_GRID)."""
        if self.render_mode != "rgb_array" or self.viewport_camera_controller is None:
            return super().render(recompute)
        rows, cols = MOSAIC_GRID
        if self.num_envs != rows * cols:
            raise RuntimeError(f"Mosaic rendering expects exactly {rows * cols} environments.")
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
        return np.concatenate([np.concatenate(frames[row * cols:(row + 1) * cols], axis=1)
                               for row in range(rows)], axis=0)

    def close(self):
        """Disable asset tracking before base cleanup removes the scene."""
        controller = getattr(self, "viewport_camera_controller", None)
        if controller is not None and not self._is_closed:
            controller.update_view_to_world()
        super().close()
