# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject
from isaaclab.markers import VisualizationMarkers
from isaaclab.sim.utils.stage import get_current_stage
from isaaclab.utils.buffers import CircularBuffer
from isaaclab.utils.math import (quat_apply, quat_unique, quat_error_magnitude,
                                 combine_frame_transforms, subtract_frame_transforms)
from pxr import Gf, UsdPhysics

from lib.env.G1.base.G1_base_env import G1BaseEnv
from .G1_spinal_env_cfg import G1SpinalEnvCfg
from .commands import LimbPoseCommand


class G1SpinalEnv(G1BaseEnv):
    cfg: G1SpinalEnvCfg

    def __init__(self, cfg: G1SpinalEnvCfg, render_mode: str | None = None, **kwargs):
        cfg._update_history_spaces()
        super().__init__(cfg, render_mode, **kwargs)

        # Observation and critic-state histories
        self._observation_history = CircularBuffer(
            max_len=self.cfg.observation_history_length, batch_size=self.num_envs, device=self.device
        )
        self._state_history = CircularBuffer(
            max_len=self.cfg.state_history_length, batch_size=self.num_envs, device=self.device
        )

        # Commands for reference generator
        self.commands = LimbPoseCommand(self.cfg.commands, self._robot, self.device)

        # Limb bodies in command order: hand L/R, elbow L/R, foot L/R (hands and feet carry orientation)
        self.limb_body_ids, _ = self._robot.find_bodies(self.commands.body_names, preserve_order=True)
        self.rot_limb_ids = [0, 1, 4, 5]

        # Per-joint action scale: Set to each maximum joint's range of motion
        default_joint_pos = self._robot.data.default_joint_pos
        self.soft_joint_pos_limits = self._robot.data.soft_joint_pos_limits
        self.action_scale = self.cfg.action_scale_factor * torch.maximum(
            default_joint_pos - self.soft_joint_pos_limits[..., 0], self.soft_joint_pos_limits[..., 1] - default_joint_pos)

        # Robot property
        self.total_mass = self._robot.data.default_mass.sum(dim=-1).to(self.device)

        # Suspension: torso position in the pelvis frame at the default pose (waist at zero), from FK
        torso_frame = self.commands.chain.forward_kinematics(default_joint_pos[:, self.commands.pk_joint_ids])["torso_link"]
        self.torso_offset_b = torso_frame.get_matrix()[:, :3, 3]
        self.jig_points_b = torch.tensor(self.cfg.jig_points, dtype=torch.float, device=self.device).repeat(self.num_envs, 1, 1)
        self.jig_targets_w = torch.zeros((self.num_envs, 2, 3), dtype=torch.float, device=self.device)
        self.ball_pivot_b = torch.tensor(self.cfg.ball_pivot, dtype=torch.float, device=self.device).repeat(self.num_envs, 1)
        self.jig_error = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        # self.applied_gravity_scale = 1.0

        # Intermediate values
        self.root_ang_vel_b     = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.projected_gravity  = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.joint_pos          = torch.zeros((self.num_envs, self._robot.num_joints), dtype=torch.float, device=self.device)
        self.joint_vel          = torch.zeros((self.num_envs, self._robot.num_joints), dtype=torch.float, device=self.device)
        self.limb_pos_b         = torch.zeros((self.num_envs, 6, 3), dtype=torch.float, device=self.device)
        self.limb_quat_b        = torch.zeros((self.num_envs, 6, 4), dtype=torch.float, device=self.device)
        self.limb_pos_err       = torch.zeros((self.num_envs, 6), dtype=torch.float, device=self.device)
        self.limb_rot_err       = torch.zeros((self.num_envs, 4), dtype=torch.float, device=self.device)
        self.self_collision     = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.policy_frame       = torch.zeros((self.num_envs, self.cfg.observation_space // self.cfg.observation_history_length),
                                              dtype=torch.float, device=self.device)

        # Prev action
        self.prev_actions = torch.zeros((self.num_envs, self._robot.num_joints), device=self.device)

        # Regularization
        self.out_of_limits_joint    = torch.zeros((self.num_envs, self._robot.num_joints), dtype=torch.float, device=self.device)
        self.out_of_limits_torque   = torch.zeros((self.num_envs, self._robot.num_joints), dtype=torch.float, device=self.device)

        # FK check runs once after the first physics step
        self.fk_checked = False

        # Visualization
        debug_vis = self.num_envs <= 32
        self.set_debug_vis(debug_vis)


    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "target_frame_visualizer"):
                self.target_frame_visualizer = VisualizationMarkers(self.cfg.target_frame_visualizer_cfg)
            if not hasattr(self, "current_frame_visualizer"):
                self.current_frame_visualizer = VisualizationMarkers(self.cfg.current_frame_visualizer_cfg)
            if not hasattr(self, "elbow_target_visualizer"):
                self.elbow_target_visualizer = VisualizationMarkers(self.cfg.elbow_target_visualizer_cfg)
            self.target_frame_visualizer.set_visibility(True)
            self.current_frame_visualizer.set_visibility(True)
            self.elbow_target_visualizer.set_visibility(True)
        else:
            if hasattr(self, "target_frame_visualizer"):
                self.target_frame_visualizer.set_visibility(False)
            if hasattr(self, "current_frame_visualizer"):
                self.current_frame_visualizer.set_visibility(False)
            if hasattr(self, "elbow_target_visualizer"):
                self.elbow_target_visualizer.set_visibility(False)


    def _debug_vis_callback(self, event):
        if not self._robot.is_initialized:
            return
        # Command poses: pelvis frame -> world frame
        root_pos = self._robot.data.root_link_pos_w.unsqueeze(1).repeat(1, 6, 1)
        root_quat = self._robot.data.root_link_quat_w.unsqueeze(1).repeat(1, 6, 1)
        target_pos, target_quat = combine_frame_transforms(root_pos.reshape(-1, 3), root_quat.reshape(-1, 4),
                                                           self.commands.pos_b.reshape(-1, 3), self.commands.quat_b.reshape(-1, 4))
        target_pos, target_quat = target_pos.reshape(-1, 6, 3), target_quat.reshape(-1, 6, 4)
        # Current hand/foot frames
        frame_body_ids = [self.limb_body_ids[k] for k in self.rot_limb_ids]
        current_pos = self._robot.data.body_link_pos_w[:, frame_body_ids]
        current_quat = self._robot.data.body_link_quat_w[:, frame_body_ids]

        # display markers
        self.target_frame_visualizer.visualize(target_pos[:, self.rot_limb_ids].reshape(-1, 3),
                                               target_quat[:, self.rot_limb_ids].reshape(-1, 4))
        self.current_frame_visualizer.visualize(current_pos.reshape(-1, 3), current_quat.reshape(-1, 4))
        self.elbow_target_visualizer.visualize(target_pos[:, 2:4].reshape(-1, 3))

    def _setup_scene(self):
        super()._setup_scene()
        if self.cfg.suspension_mode == "ball":
            # Kinematic anchor and a spherical joint to the torso pivot; rotation stays free
            self._anchor = RigidObject(self.cfg.anchor)
            self.scene.rigid_objects["anchor"] = self._anchor
            ball_joint = UsdPhysics.SphericalJoint.Define(get_current_stage(), "/World/envs/env_0/BallJoint")
            ball_joint.CreateBody0Rel().SetTargets(["/World/envs/env_0/Anchor"])
            ball_joint.CreateBody1Rel().SetTargets(["/World/envs/env_0/Robot/torso_link"])
            ball_joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.0))
            ball_joint.CreateLocalPos1Attr(Gf.Vec3f(*self.cfg.ball_pivot))
            ball_joint.CreateExcludeFromArticulationAttr(True)
        # clone and replicate
        self.scene.clone_environments(copy_from_source=False)
        # No ground; robots of different envs must not collide
        self.scene.filter_collisions(global_prim_paths=[])
        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)
        # add commands cfg
        self.cfg.commands.num_envs = self.scene.num_envs
        self.cfg.commands.step_dt = self.step_dt


    def _pre_physics_step(self, actions: torch.Tensor):
        self.actions = actions
        # Per-joint scale: action +/-1 spans the larger default-to-soft-limit margin of each joint
        self.processed_actions = actions * self.action_scale

        # # Gravity curriculum: global PhysX gravity, same for every env (needs `import carb`)
        # if self.cfg.gravity_scale != self.applied_gravity_scale:
        #     self.sim.cfg.gravity = (0.0, 0.0, -9.81 * self.cfg.gravity_scale)  # keeps the jig feed-forward in sync
        #     self.sim.physics_sim_view.set_gravity(carb.Float3(*self.sim.cfg.gravity))
        #     self.applied_gravity_scale = self.cfg.gravity_scale


    def _apply_action(self):
        # Joint PD targets inside the soft limits
        target = torch.clamp(self._robot.data.default_joint_pos + self.processed_actions,
                             self.soft_joint_pos_limits[..., 0], self.soft_joint_pos_limits[..., 1])
        self._robot.set_joint_position_target(target)

        torso_id = self.torso_link_ids[0]
        torso_quat = self._robot.data.body_link_quat_w[:, torso_id]
        if self.cfg.suspension_mode == "force":
            # Two spring-damper hangers on the torso, each carrying half of the robot weight
            point_pos = self._robot.data.body_link_pos_w[:, torso_id].unsqueeze(1) + \
                        quat_apply(torso_quat.unsqueeze(1).repeat(1, 2, 1), self.jig_points_b)            # [E, 2, 3]
            lever = point_pos - self._robot.data.body_com_pos_w[:, torso_id].unsqueeze(1)                 # from torso CoM
            point_vel = self._robot.data.body_com_lin_vel_w[:, torso_id].unsqueeze(1) + \
                        torch.cross(self._robot.data.body_com_ang_vel_w[:, torso_id].unsqueeze(1).repeat(1, 2, 1), lever, dim=-1)
            point_err = self.jig_targets_w - point_pos

            # Comment out an axis to free it (z also carries the weight feed-forward)
            jig_force = torch.zeros_like(point_pos)
            jig_force[..., 0] = self.cfg.jig_kp * point_err[..., 0] - self.cfg.jig_kd * point_vel[..., 0]
            jig_force[..., 1] = self.cfg.jig_kp * point_err[..., 1] - self.cfg.jig_kd * point_vel[..., 1]
            jig_force[..., 2] = self.cfg.jig_kp * point_err[..., 2] - self.cfg.jig_kd * point_vel[..., 2] + \
                                0.5 * self.total_mass.unsqueeze(-1) * -self.sim.cfg.gravity[2]

            # Net wrench at the torso CoM; the instantaneous composer refreshes link poses every substep
            self._robot.instantaneous_wrench_composer.add_forces_and_torques(
                forces=jig_force.sum(dim=1, keepdim=True),
                torques=torch.cross(lever, jig_force, dim=-1).sum(dim=1, keepdim=True),
                body_ids=self.torso_link_ids,
                is_global=True,
            )
            self.jig_error = torch.norm(point_err, dim=-1).mean(dim=-1)
        else:
            # Ball joint drift: torso pivot vs anchor
            pivot_pos = self._robot.data.body_link_pos_w[:, torso_id] + quat_apply(torso_quat, self.ball_pivot_b)
            self.jig_error = torch.norm(pivot_pos - self._anchor.data.root_pos_w, dim=-1)


    def _get_observations(self) -> torch.Tensor:
        self.policy_frame = torch.cat(
            [
                self.commands.command,                                  # [E, 34]
                self.projected_gravity,                                 # [E, 3]
                self.root_ang_vel_b,                                    # [E, 3]
                self.joint_pos - self._robot.data.default_joint_pos,    # [E, 23]
                self.joint_vel,                                         # [E, 23]
                self.prev_actions,                                      # [E, 23]
            ], dim=-1)

        # Flatten policy steps in order from oldest to newest.
        self._observation_history.append(self.policy_frame)
        return self._observation_history.buffer.flatten(start_dim=1)


    def _get_states(self) -> torch.Tensor:
        state = torch.cat(
            [
                self.policy_frame,                                          # [E, 109]
                self.commands.q_start - self._robot.data.default_joint_pos, # [E, 23]
                self.commands.q_start - self.joint_pos,                     # [E, 23]
                self.limb_pos_b.flatten(start_dim=1),                       # [E, 18]
                self.limb_quat_b[:, self.rot_limb_ids].flatten(start_dim=1),# [E, 16]
                self.limb_pos_err,                                          # [E, 6]
                self.limb_rot_err,                                          # [E, 4]
            ], dim=-1)
        self._state_history.append(state)
        return self._state_history.buffer.flatten(start_dim=1)


    def _get_rewards(self) -> torch.Tensor:
        # Task-space tracking (left/right averaged)
        hand_pos_rewards  = torch.exp(-torch.square(self.limb_pos_err[:, 0:2]) / 0.1**2).mean(dim=-1)
        elbow_pos_rewards = torch.exp(-torch.square(self.limb_pos_err[:, 2:4]) / 0.1**2).mean(dim=-1)
        foot_pos_rewards  = torch.exp(-torch.square(self.limb_pos_err[:, 4:6]) / 0.1**2).mean(dim=-1)
        hand_rot_rewards  = torch.exp(-torch.square(self.limb_rot_err[:, 0:2]) / 0.5**2).mean(dim=-1)
        foot_rot_rewards  = torch.exp(-torch.square(self.limb_rot_err[:, 2:4]) / 0.5**2).mean(dim=-1)

        # Self-collision event (on/off)
        self_collision_penalty = -self.self_collision.float()

        # Joint penalty
        joint_limit_penalty         = -torch.sum(self.out_of_limits_joint, dim=1)
        joint_torque_limit_penalty  = -torch.sum(self.out_of_limits_torque, dim=1)
        joint_torque_penalty        = -torch.sum(torch.square(self._robot.data.applied_torque), dim=1)
        joint_vel_penalty           = -torch.sum(torch.square(self.joint_vel), dim=1)
        action_rate_penalty         = -torch.sum(torch.square(self.actions - self.prev_actions), dim=1)

        # Reward combination
        rewards = self.cfg.w_track_hand_pos      * hand_pos_rewards            + \
                  self.cfg.w_track_hand_rot      * hand_rot_rewards            + \
                  self.cfg.w_track_elbow_pos     * elbow_pos_rewards           + \
                  self.cfg.w_track_foot_pos      * foot_pos_rewards            + \
                  self.cfg.w_track_foot_rot      * foot_rot_rewards            + \
                  self.cfg.w_self_collision      * self_collision_penalty      + \
                  self.cfg.w_limits              * joint_limit_penalty         + \
                  self.cfg.w_joint_torque_limit  * joint_torque_limit_penalty  + \
                  self.cfg.w_joint_torque        * joint_torque_penalty        + \
                  self.cfg.w_joint_vel           * joint_vel_penalty           + \
                  self.cfg.w_action_rate         * action_rate_penalty

        # Update Prev Actions
        # NOTE: The previous action should be raw action, not scaled action.
        self.prev_actions = self.actions.clone()

        # Reward Info for logging
        self.extras["reward"] = {
            # ==========================================
            # Task Reward (+)
            # ==========================================
            "Task Reward / Hand_Pos"              : hand_pos_rewards,
            "Task Reward / Hand_Rot"              : hand_rot_rewards,
            "Task Reward / Elbow_Pos"             : elbow_pos_rewards,
            "Task Reward / Foot_Pos"              : foot_pos_rewards,
            "Task Reward / Foot_Rot"              : foot_rot_rewards,

            # ==========================================
            # Task Penalty (-)
            # ==========================================
            "Task Penalty / Self_Collision"       : self_collision_penalty,
            "Task Penalty / Joint_Limit"          : joint_limit_penalty,
            "Task Penalty / Torque_Limit"         : joint_torque_limit_penalty,
            "Task Penalty / Torque"               : joint_torque_penalty,
            "Task Penalty / Joint_Vel"            : joint_vel_penalty,
            "Task Penalty / Action_Rate"          : action_rate_penalty,

            # ==========================================
            # Diagnostics
            # ==========================================
            "Diagnostics / Hand_Pos_Err_m"        : self.limb_pos_err[:, 0:2].mean(dim=-1),
            "Diagnostics / Elbow_Pos_Err_m"       : self.limb_pos_err[:, 2:4].mean(dim=-1),
            "Diagnostics / Foot_Pos_Err_m"        : self.limb_pos_err[:, 4:6].mean(dim=-1),
            "Diagnostics / Hand_Rot_Err_rad"      : self.limb_rot_err[:, 0:2].mean(dim=-1),
            "Diagnostics / Foot_Rot_Err_rad"      : self.limb_rot_err[:, 2:4].mean(dim=-1),
            "Diagnostics / Jig_Error_m"           : self.jig_error,
            "Diagnostics / Resample_Time_s"       : torch.full_like(self.jig_error, sum(self.cfg.commands.resampling_time_range) / 2),
            "Diagnostics / Command_Speed_Limit"   : torch.full_like(self.jig_error, self.cfg.commands.command_speed_limit),
        }

        return rewards


    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._compute_intermediate_values()

        # One-time FK check after the first physics step: FK(measured q) must match the simulated limb poses
        if not self.fk_checked:
            root_pos = self._robot.data.root_link_pos_w.unsqueeze(1).repeat(1, 6, 1)
            root_quat = self._robot.data.root_link_quat_w.unsqueeze(1).repeat(1, 6, 1)
            sim_pos, sim_quat = subtract_frame_transforms(root_pos.reshape(-1, 3), root_quat.reshape(-1, 4),
                                                          self._robot.data.body_link_pos_w[:, self.limb_body_ids].reshape(-1, 3),
                                                          self._robot.data.body_link_quat_w[:, self.limb_body_ids].reshape(-1, 4))
            pos_gap = torch.norm(self.limb_pos_b.reshape(-1, 3) - sim_pos, dim=-1).max().item()
            rot_gap = quat_error_magnitude(self.limb_quat_b.reshape(-1, 4), quat_unique(sim_quat)).max().item()
            if pos_gap > 1e-3 or rot_gap > 1e-2:
                raise RuntimeError(f"FK mismatch against the simulator: position {pos_gap:.4f} m, rotation {rot_gap:.4f} rad.")
            self.fk_checked = True

        # No termination: episodes end only by time-out
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        died = torch.zeros_like(time_out)
        return died, time_out


    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES
        # Randomization by Event-based randomizer
        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)

        # Clear history for environments starting a new episode.
        self._observation_history.reset(env_ids)
        self._state_history.reset(env_ids)

        # Single Agent
        self.prev_actions[env_ids] = 0.0

        # Hanger targets: torso points at the reset root pose (root pose buffers are updated on write)
        root_quat = self._robot.data.root_link_quat_w[env_ids].unsqueeze(1).repeat(1, 2, 1)
        self.jig_targets_w[env_ids] = self._robot.data.root_link_pos_w[env_ids].unsqueeze(1) + \
                                      quat_apply(root_quat, self.torso_offset_b[env_ids].unsqueeze(1) + self.jig_points_b[env_ids])

        # Command resampling
        self.commands.reset(env_ids)

        self._compute_intermediate_values(env_ids)


    def _compute_intermediate_values(self, env_ids: torch.Tensor | None = None):
        i = env_ids if env_ids is not None else self._robot._ALL_INDICES
        # Attitude & angular velocity of the pelvis
        self.root_ang_vel_b[i] = self._robot.data.root_ang_vel_b[i]
        self.projected_gravity[i] = self._robot.data.projected_gravity_b[i]

        # Joint Angle & Velocity
        self.joint_pos[i], self.joint_vel[i] = self._robot.data.joint_pos[i], self._robot.data.joint_vel[i]

        # Limb poses in the pelvis frame (hand L/R, elbow L/R, foot L/R) from FK of the measured joints.
        # Same as the simulator link poses (checked once in _get_dones), and also valid right after reset,
        # when the simulator link buffers still hold the previous episode.
        self.limb_pos_b[i], self.limb_quat_b[i] = self.commands.forward_kinematics(self.joint_pos[i])

        # Tracking errors against the current command
        self.limb_pos_err[i] = torch.norm(self.commands.pos_b[i] - self.limb_pos_b[i], dim=-1)
        self.limb_rot_err[i] = quat_error_magnitude(self.commands.quat_b[i][:, self.rot_limb_ids].reshape(-1, 4),
                                                    self.limb_quat_b[i][:, self.rot_limb_ids].reshape(-1, 4)).reshape(-1, 4)

        # Self-collision event: any link in contact within the sensor history (there is no ground)
        self.self_collision[i] = (torch.norm(self.contact_sensors.data.net_forces_w_history[i], dim=-1)
                                  > self.cfg.self_collision_force).flatten(start_dim=1).any(dim=1)

        # Regularization Parameter
        self.out_of_limits_joint[i]  = -(self.joint_pos[i] - self._robot.data.soft_joint_pos_limits[i, :, 0]).clip(max=0.0) + \
                                        (self.joint_pos[i] - self._robot.data.soft_joint_pos_limits[i, :, 1]).clip(min=0.0)
        self.out_of_limits_torque[i] = (torch.abs(self._robot.data.applied_torque[i]) - self._robot.data.joint_effort_limits[i] * self.cfg.soft_torque_limit).clip(min=0.0)
