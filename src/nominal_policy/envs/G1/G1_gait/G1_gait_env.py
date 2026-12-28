# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import copy

import isaaclab.sim as sim_utils
from isaaclab.terrains import TerrainImporter
from isaaclab.markers import VisualizationMarkers
from isaaclab.utils.buffers import CircularBuffer

from isaaclab.utils.math import quat_apply_inverse, yaw_quat, euler_xyz_from_quat, quat_apply, matrix_from_quat

from lib.domain_randomizer.commander import UniformNonHolonomicCommand, UniformVelocityCommand
from lib.env.G1.base.G1_base_env import G1BaseEnv
from .G1_gait_env_cfg import G1GaitEnvCfg
from .commands import BodyVelocityCommand

# TODO: 아직 학습이 제대로 되지 않음 Reward shaping 필요

class G1GaitEnv(G1BaseEnv):
    cfg: G1GaitEnvCfg

    def __init__(self, cfg: G1GaitEnvCfg, render_mode: str | None = None, **kwargs):
        cfg._update_history_spaces()
        super().__init__(cfg, render_mode, **kwargs)
        if cfg.collect_arl_metrics:
            feet = ["left_ankle_roll_link", "right_ankle_roll_link"]
            self.arl_foot_ids, _ = self._robot.find_bodies(feet, preserve_order=True)
            self.arl_contact_ids, _ = self.contact_sensors.find_bodies(feet, preserve_order=True)
            # Explicit [left, right] joint order for upper-body diagnostics.
            def side_ids(name):
                ids, _ = self._robot.find_joints([f"left_{name}", f"right_{name}"], preserve_order=True)
                return ids
            self.arl_shoulder_pitch_ids = side_ids("shoulder_pitch_joint")
            self.arl_hip_pitch_ids = side_ids("hip_pitch_joint")
            # Shoulder roll/yaw and elbow per side, summarized as RMS.
            self.arl_arm_other_ids = [
                self._robot.find_joints([f"{side}_shoulder_roll_joint", f"{side}_shoulder_yaw_joint",
                                         f"{side}_elbow_joint"], preserve_order=True)[0]
                for side in ("left", "right")
            ]
            self.arl_waist_yaw_ids, _ = self._robot.find_joints(["waist_yaw_joint"])

        # Store one observation history per policy.
        policy_ids = self.cfg.possible_agents if self.cfg.num_agents > 1 else ("policy",)
        self._observation_history = {
            policy_id: CircularBuffer(
                max_len=self.cfg.observation_history_length, batch_size=self.num_envs, device=self.device
            )
            for policy_id in policy_ids
        }

        # Both critics receive the same joint and base state.
        self._state_history = None
        if self.cfg.num_agents > 1:
            self._state_history = CircularBuffer(
                max_len=self.cfg.state_history_length, batch_size=self.num_envs, device=self.device
            )

        total_body_ids, _ = self.contact_sensors.find_bodies(".*")
        self.allowed_collision_link_ids, _ = self.contact_sensors.find_bodies(self.cfg.allowed_collision_bodies)
        self.denied_collision_link_ids = [body_id for body_id in total_body_ids if body_id not in self.allowed_collision_link_ids]

        self.leg_collision_link_ids, _ = self.contact_sensors.find_bodies([
            r"pelvis",
            r".*_hip_.*_link",
            r".*_knee_link",
            r".*_ankle_.*_link",
        ])

        self.arm_collision_link_ids, _ = self.contact_sensors.find_bodies([
            r"torso_link",
            r".*_shoulder_.*_link",
            r".*_elbow_link",
            r".*_wrist_.*_(?:link|rubber_hand)",
        ])

        self.denied_collision_link_leg_ids = [bid for bid in self.leg_collision_link_ids if bid not in self.allowed_collision_link_ids]
        self.denied_collision_link_arm_ids = [bid for bid in self.arm_collision_link_ids if bid not in self.allowed_collision_link_ids]

        # Joint ids
        self.arm_all_joint_ids, _ = self._robot.find_joints([r".*_shoulder_(roll|pitch|yaw)_joint",
                                                             r".*_elbow_joint",
                                                             r".*_wrist_(roll|pitch|yaw)_joint",])
        
        self.swing_joint_ids, _ = self._robot.find_joints([r".*_shoulder_pitch_joint"])
        # Arm bodies (shoulder/elbow/wrist incl. hand) for the momentum contribution split.
        self.arm_body_ids, _ = self._robot.find_bodies([r".*_shoulder_.*_link", r".*_elbow_link",
                                                        r".*_wrist_.*"])

        # Commands for reference generator
        self.commands = BodyVelocityCommand(self.cfg.commands, self._robot, self.device)

        # Action Mapping
        self.mapping_sort_ids = torch.argsort(torch.tensor(self.total_arm_joint_ids + self.total_leg_joint_ids, device=self.device))

        # Action scale factor
        if self.cfg.num_agents > 1:
            self.cfg.action_scale_factor["arm"][1] = self.total_arm_joint_ids
            self.cfg.action_scale_factor["leg"][1] = self.total_leg_joint_ids

        # Intermediate values
        self.root_pos_w         = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.root_rot_w         = torch.zeros((self.num_envs, 4), dtype=torch.float, device=self.device)
        self.root_lin_vel_w     = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.root_ang_vel_w     = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.root_lin_vel_b     = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.root_ang_vel_b     = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.vel_yaw            = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.CoM                = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.root_heading       = torch.zeros((self.num_envs, 1), dtype=torch.float, device=self.device)
        self.projected_gravity  = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.joint_pos          = torch.zeros((self.num_envs, self._robot.num_joints), dtype=torch.float, device=self.device)
        self.joint_vel          = torch.zeros((self.num_envs, self._robot.num_joints), dtype=torch.float, device=self.device)
        self.command_inputs_b   = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.command_inputs_w   = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.command_inputs_yaw = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        # Raw command intent (vx, vy, wz) in the robot yaw frame.
        self.command_intent     = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.air_time           = torch.zeros((self.num_envs, 2), dtype=torch.float, device=self.device)
        self.contact_time       = torch.zeros((self.num_envs, 2), dtype=torch.float, device=self.device)
        self.foot_pos_w         = torch.zeros((self.num_envs, 2, 3), dtype=torch.float, device=self.device)
        self.foot_rot_w         = torch.zeros((self.num_envs, 2, 4), dtype=torch.float, device=self.device)

        # Robot property
        self.robot_mass = self._robot.data.default_mass.to(self.device)
        inertia = self._robot.data.default_inertia
        self.robot_inertia = inertia.reshape(*inertia.shape[:2], 3, 3).to(self.device)  # CoM inertia, link frame
        self.total_mass = self._robot.data.default_mass.sum(dim=-1).to(self.device)

        # Contact states
        self.is_contacts = torch.zeros((self.num_envs, 2), dtype=torch.bool, device=self.device)
        self.illegal_force = torch.zeros((self.num_envs, len(self.denied_collision_link_ids), 3), dtype=torch.float, device=self.device)
        self.illegal_leg_force = torch.zeros((self.num_envs, len(self.denied_collision_link_leg_ids), 3), dtype=torch.float, device=self.device)
        self.illegal_arm_force = torch.zeros((self.num_envs, len(self.denied_collision_link_arm_ids), 3), dtype=torch.float, device=self.device)

        # Gait guidance (Foot State)
        self.foot_on_swing = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device) # True foot is on command (=swing)

        self.support_foot_pos = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device)
        self.support_foot_rot = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device) 

        # Target Height
        self.z_c = self.cfg.z_c * torch.ones(self.num_envs, dtype=torch.float, device=self.device)

        # Prev action
        if self.cfg.num_agents > 1:
            # Multi Agent
            self.prev_actions = {
                    "leg": torch.zeros((self.num_envs, len(self.total_leg_joint_ids)), device=self.device),
                    "arm": torch.zeros((self.num_envs, len(self.total_arm_joint_ids)), device=self.device)}
        else:
            # Single Agent
            self.prev_actions = torch.zeros((self.num_envs, self._robot.num_joints), device=self.device)

        # Geometry vector
        self.forward_vec = torch.tensor([1.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1)

        # Regularization
        self.out_of_limits_joint    = torch.zeros((self.num_envs, self._robot.num_joints), dtype=torch.float, device=self.device)
        self.out_of_limits_torque   = torch.zeros((self.num_envs, self._robot.num_joints), dtype=torch.float, device=self.device)
        self.deviation_swing        = torch.zeros((self.num_envs, len(self.swing_joint_ids)), dtype=torch.float, device=self.device)
        self.deviation_hip_xz       = torch.zeros((self.num_envs, len(self.hip_xz_joint_ids)), dtype=torch.float, device=self.device)
        self.deviation_arms         = torch.zeros((self.num_envs, len(self.arm_all_joint_ids)), dtype=torch.float, device=self.device)
        self.deviation_torso        = torch.zeros((self.num_envs, len(self.torso_joint_ids)), dtype=torch.float, device=self.device)

        # Visualization
        debug_vis = self.num_envs <= 32
        self.set_debug_vis(debug_vis)


    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "goal_vel_visualizer"):
                self.goal_vel_visualizer = VisualizationMarkers(self.cfg.goal_vel_visualizer_cfg)
            if not hasattr(self, "current_vel_visualizer"):
                self.current_vel_visualizer = VisualizationMarkers(self.cfg.current_vel_visualizer_cfg)
            # if not hasattr(self, "torso_rotation_visualizer"):
            #     self.torso_rotation_visalizer = VisualizationMarkers(self.cfg.torso_rotation_visualizer_cfg)
            self.goal_vel_visualizer.set_visibility(True)
            self.current_vel_visualizer.set_visibility(True)
            # self.torso_rotation_visalizer.set_visibility(True)
        else:
            if hasattr(self, "goal_vel_visualizer"):
                self.goal_vel_visualizer.set_visibility(False)
            if hasattr(self, "current_vel_visualizer"):
                self.current_vel_visualizer.set_visibility(False)
            # if hasattr(self, "torso_rotation_visualizer"):
                # self.torso_rotation_visalizer.set_visibility(False)


    def _debug_vis_callback(self, event):
        if not self._robot.is_initialized:
            return
        # ============== Arrow ================ # 
        # Arrow: get marker location
        base_pos_w = self._robot.data.root_pos_w.clone()
        base_pos_w[:, 2] += 0.6
        # Arrow: resolve the scales and quaternions
        vel_des_arrow_scale, vel_des_arrow_quat = self.commands._resolve_xy_velocity_to_arrow(scale=self.goal_vel_visualizer.cfg.markers["arrow"].scale,
                                                                                              xy_velocity=self.commands.command_b)
        
        vel_arrow_scale, vel_arrow_quat = self.commands._resolve_xy_velocity_to_arrow(scale=self.current_vel_visualizer.cfg.markers["arrow"].scale,
                                                                                      xy_velocity=self._robot.data.root_lin_vel_b[:, :2])

        # =============== Torso ================
        torso_pos = self._robot.data.body_link_pos_w[:, self.torso_link_ids].reshape(-1, 3)
        torso_rot = self._robot.data.body_link_quat_w[:, self.torso_link_ids].reshape(-1, 4)

        # display markers
        self.goal_vel_visualizer.visualize(base_pos_w, vel_des_arrow_quat, vel_des_arrow_scale)
        self.current_vel_visualizer.visualize(base_pos_w, vel_arrow_quat, vel_arrow_scale)
        # self.torso_rotation_visalizer.visualize(translations=torso_pos, orientations=torso_rot)

    def _setup_scene(self):
        super()._setup_scene()
        # clone and replicate
        self.scene.clone_environments(copy_from_source=False)
        # add ground plane
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = TerrainImporter(self.cfg.terrain)
        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)
        # add commands cfg
        self.cfg.commands.num_envs = self.scene.num_envs
        self.cfg.commands.step_dt = self.step_dt


    def _get_observations(self) -> dict[str, torch.Tensor] | torch.Tensor:
        # Publish the command after commander.update() so the action and the next reward
        # see the same command snapshot.
        self._cache_commands(self._robot._ALL_INDICES)
        if self.cfg.num_agents > 1:
            # Multi Agent
            observations = {
                "arm": torch.cat(
                    [
                        self.root_lin_vel_b,                                # [E, 3]
                        self.root_ang_vel_b,                                # [E, 3]
                        self.projected_gravity,                             # [E, 3]
                        self.command_inputs_b,                              # [E, 3]
                        self.joint_pos[:, self.total_arm_joint_ids],        # [E, 11]
                        self.joint_vel[:, self.total_arm_joint_ids],        # [E, 11]
                        self.prev_actions["arm"]                            # [E, 11]
                    ],
                    dim=-1
                ),
                "leg": torch.cat(
                    [
                        self.root_lin_vel_b,                                # [E, 3]
                        self.root_ang_vel_b,                                # [E, 3]
                        self.projected_gravity,                             # [E, 3]
                        self.command_inputs_b,                              # [E, 3]
                        self.joint_pos[:, self.total_leg_joint_ids],        # [E, 12]
                        self.joint_vel[:, self.total_leg_joint_ids],        # [E, 12]
                        self.prev_actions["leg"]                            # [E, 12]
                    ],
                    dim=-1
                )
            }
        else:
            # Single Agent
            observation = torch.cat(
                [
                    self.root_lin_vel_b,                                # [E, 3]
                    self.root_ang_vel_b,                                # [E, 3]
                    self.projected_gravity,                             # [E, 3]
                    self.command_inputs_b,                              # [E, 3]
                    self.joint_pos,                                     # [E, 23]
                    self.joint_vel,                                     # [E, 23]
                    self.prev_actions,                                  # [E, 23]
                ], dim=-1)
            observations = {"policy": observation}

        # Flatten policy steps in order from oldest to newest.
        for policy_id, observation in observations.items():
            history = self._observation_history[policy_id]
            history.append(observation)
            observations[policy_id] = history.buffer.flatten(start_dim=1)

        return observations if self.cfg.num_agents > 1 else observations["policy"]


    def _get_states(self) -> dict[str, torch.Tensor] | None:
        if self._state_history is None:
            return None

        total_joint_ids = self.total_leg_joint_ids + self.total_arm_joint_ids
        shared_states = torch.cat(
            [
                self.root_pos_w[:, 2:3],                            # [E, 1]
                self.root_lin_vel_b,                                # [E, 3]
                self.root_ang_vel_b,                                # [E, 3]
                self.projected_gravity,                             # [E, 3]
                self.command_inputs_b,                              # [E, 3]
                self.joint_pos[:, total_joint_ids],                 # [E, 23]
                self.joint_vel[:, total_joint_ids],                 # [E, 23]
                self.prev_actions["leg"],                           # [E, 12]
                self.prev_actions["arm"],                           # [E, 11]
            ],
            dim=-1,
        )
        self._state_history.append(shared_states)
        state_history = self._state_history.buffer.flatten(start_dim=1)
        return {"arm": state_history, "leg": state_history}


    def _get_rewards(self) -> torch.Tensor:
        # Tracking command
        lin_vel_error = torch.square(self.command_inputs_yaw[:, :2] - self.vel_yaw[:, :2])
        # lin_vel_error *= 1 / torch.square(1 + torch.norm(self.command_inputs_yaw[:, :2], dim=-1)).unsqueeze(-1)
        lin_vel_error = torch.sum(lin_vel_error, dim=-1)
        lin_vel_rewards = torch.exp(-lin_vel_error / 0.5**2)

        # Yaw-rate tracking of the body-frame command (no heading target).
        yaw_rate_error = torch.square(self.command_inputs_b[:, 2] - self.root_ang_vel_w[:, 2])
        ang_vel_rewards = torch.exp(-yaw_rate_error / 0.5**2)

        # Height
        height_error  = torch.square(self.root_pos_w[:, 2] - self.z_c)
        height_rewards  = torch.exp(-height_error / 0.5**2)

        # Upright penalty 
        tilting = torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)
        upright_rewards = torch.exp(-tilting / 0.2**2)

        # Measure uninterrupted single support for the current stance foot.
        single_support_time = torch.minimum(self.contact_time, self.air_time.flip(dims=(1,))).amax(dim=1)
        # Scale support duration to a maximum reward of one.
        single_contact_rewards = (single_support_time >= self.cfg.single_contact_window).float()

        # Feet airtime
        # Allow substep timestamp rounding at the control-step boundary.
        first_contact = self.contact_sensors.compute_first_contact(
            self.step_dt, abs_tol=0.5 * self.physics_dt
        )[:, self.ankle_contact_roll_link_ids]
        last_air_time = self.contact_sensors.data.last_air_time[:, self.ankle_contact_roll_link_ids]
        # Require a recorded swing before scoring a touchdown.
        touchdown = first_contact & (last_air_time > 0.0)
        air_time_rewards = ((last_air_time - self.cfg.air_time_threshold) * touchdown).sum(dim=-1)

        # Stand-still command (zero linear and yaw rate): give full gait rewards so
        # stepping in place is not rewarded. Turning in place keeps the normal gait rewards.
        linear_cmd = torch.norm(self.command_intent[:, :2], dim=-1) >= 1e-6
        yaw_cmd = self.command_intent[:, 2].abs() >= 1e-6
        stand_cmd = ~linear_cmd & ~yaw_cmd
        single_contact_rewards = torch.where(stand_cmd, torch.ones_like(single_contact_rewards), single_contact_rewards)
        air_time_rewards = torch.where(stand_cmd, torch.ones_like(air_time_rewards), air_time_rewards)

        # Termination
        terminate_penalty = -self.reset_terminated.float()
        
        # Support foot penalty
        support_x, support_y, _ = euler_xyz_from_quat(self.support_foot_rot)
        support_xy = torch.stack([support_x, support_y], dim=-1)
        support_xy = abs(wrap_to_pi(support_xy))
        support_xy_penalty = -torch.sum(support_xy, dim=-1)

        # Regularization
        # joint_deviation_swing              = -torch.sum(torch.abs(self.deviation_swing), dim=-1) * torch.exp(-torch.abs(self.root_ang_vel_w[:, 2]) / 0.5**2)
        # joint_deviation_penalty_arm        = -torch.sum(torch.abs(self.deviation_arms), dim=1) * torch.exp(-torch.norm(self.root_ang_vel_b[:, :2], dim=-1) / 0.5**2)
        
        # Deviation Regularization
        # joint_deviation_penalty_hip_xz     = -torch.sum(torch.abs(self.deviation_hip_xz), dim=-1)
        # joint_deviation_penalty_arm        = -torch.sum(torch.abs(self.deviation_arms), dim=1)
        # joint_deviation_penalty_torso      = -torch.sum(torch.abs(self.deviation_torso), dim=1)
        joint_deviation_penalty_hip_xz     = -torch.sum(torch.exp(torch.abs(self.deviation_hip_xz/ 1.5**2)), dim=1)
        joint_deviation_penalty_arm        = -torch.sum(torch.exp(torch.abs(self.deviation_arms/ 1.5**2)), dim=1)
        joint_deviation_penalty_torso      = -torch.sum(torch.exp(torch.abs(self.deviation_torso/ 1.5**2)), dim=1)

        # # Arm pose penalty while standing still: mean Huber loss of normalized deviation,
        # # so large single-joint offsets keep a gradient (0 when moving or turning).
        # arm_pose_dev = torch.abs(self.deviation_arms / self.cfg.arm_pose_stand_scale)
        # arm_pose_loss = torch.where(arm_pose_dev <= 1.0, 0.5 * arm_pose_dev.square(), arm_pose_dev - 0.5)
        # arm_pose_stand_penalty = -arm_pose_loss.mean(dim=1) * stand_cmd.float()

        # # Arm swing that cancels the legs' yaw angular momentum (indirect coordination),
        # # active only for straight translation (no yaw command).
        # rel_yaw_momentum = self.compute_relative_yaw_momentum().sum(dim=1)
        # straight_cmd = (linear_cmd & ~yaw_cmd).float()
        # ang_momentum_rewards = torch.exp(-torch.square(rel_yaw_momentum / self.cfg.ang_momentum_scale)) * straight_cmd

        # Velocity penalty
        ang_vel_xy_penalty                 = -torch.sum(torch.square(self.root_ang_vel_b[:, :2]), dim=1)
        lin_vel_z_penalty                  = -torch.square(self.root_lin_vel_w[:, 2])

        # Arm joint penalty
        joint_limit_penalty_arm         = -torch.sum(self.out_of_limits_joint[:, self.total_arm_joint_ids], dim=1)
        joint_torque_limit_penalty_arm  = -torch.sum(self.out_of_limits_torque[:, self.total_arm_joint_ids], dim=1)
        joint_torque_penalty_arm        = -torch.sum(torch.square(self._robot.data.applied_torque[:, self.total_arm_joint_ids]), dim=1)
        joint_vel_penalty_arm           = -torch.sum(torch.square(self.joint_vel[:, self.total_arm_joint_ids]), dim=1)
        if self.cfg.num_agents > 1:
            action_rate_penalty_arm     = -torch.sum(torch.square(self.actions["arm"] - self.prev_actions["arm"]), dim=1)
        else:
            action_rate_penalty_arm     = -torch.sum(torch.square(self.actions[:, self.total_arm_joint_ids] - self.prev_actions[:, self.total_arm_joint_ids]), dim=1)
        
        # Leg joint penalty
        joint_limit_penalty_leg         = -torch.sum(self.out_of_limits_joint[:, self.total_leg_joint_ids], dim=1)
        joint_torque_limit_penalty_leg  = -torch.sum(self.out_of_limits_torque[:, self.total_leg_joint_ids], dim=1)
        joint_torque_penalty_leg        = -torch.sum(torch.square(self._robot.data.applied_torque[:, self.total_leg_joint_ids]), dim=1)
        joint_vel_penalty_leg           = -torch.sum(torch.square(self.joint_vel[:, self.total_leg_joint_ids]), dim=1)
        if self.cfg.num_agents > 1:
            action_rate_penalty_leg     = -torch.sum(torch.square(self.actions["leg"] - self.prev_actions["leg"]), dim=1)
        else:
            action_rate_penalty_leg     = -torch.sum(torch.square(self.actions[:, self.total_leg_joint_ids] - self.prev_actions[:, self.total_leg_joint_ids]), dim=1)

        # Reward combination
        common_rewards = self.cfg.w_upright         * upright_rewards                 + \
                         self.cfg.w_track_height    * height_rewards                  + \
                         self.cfg.w_ang_vel_xy      * ang_vel_xy_penalty              + \
                         self.cfg.w_lin_vel_z       * lin_vel_z_penalty               + \
                         self.cfg.w_termination     * terminate_penalty
        
        # Arm penalties use shared weights times arm-only scales (1.0 keeps the original value).
        # Arm tracking terms reuse the leg tracking rewards and are appended last, so 0.0 is a no-op.
        arm_specific_rewards = self.cfg.w_deviation_arm       * joint_deviation_penalty_arm       + \
                               self.cfg.w_limits              * joint_limit_penalty_arm          + \
                               self.cfg.w_joint_torque_limit  * joint_torque_limit_penalty_arm   + \
                               self.cfg.w_joint_torque * self.cfg.w_arm_joint_torque_scale * joint_torque_penalty_arm + \
                               self.cfg.w_joint_vel    * self.cfg.w_arm_joint_vel_scale    * joint_vel_penalty_arm    + \
                               self.cfg.w_deviation_torso     * joint_deviation_penalty_torso     + \
                               self.cfg.w_action_rate  * self.cfg.w_arm_action_rate_scale  * action_rate_penalty_arm  + \
                               self.cfg.w_arm_track_lin_vel   * lin_vel_rewards                  + \
                               self.cfg.w_arm_track_ang_vel   * ang_vel_rewards                  
                            #    self.cfg.w_arm_pose_stand      * arm_pose_stand_penalty           + \
                            #    self.cfg.w_arm_ang_momentum    * ang_momentum_rewards

        leg_specific_rewards = self.cfg.w_track_lin_vel       * lin_vel_rewards                 + \
                               self.cfg.w_support_xy          * support_xy_penalty              + \
                               self.cfg.w_deviation_hip       * joint_deviation_penalty_hip_xz   + \
                               self.cfg.w_track_ang_vel       * ang_vel_rewards                 + \
                               self.cfg.w_limits              * joint_limit_penalty_leg         + \
                               self.cfg.w_joint_torque_limit  * joint_torque_limit_penalty_leg  + \
                               self.cfg.w_joint_torque        * joint_torque_penalty_leg        + \
                               self.cfg.w_joint_vel           * joint_vel_penalty_leg           + \
                               self.cfg.w_single_contact      * single_contact_rewards          + \
                               self.cfg.w_feet_air_time       * air_time_rewards                + \
                               self.cfg.w_action_rate         * action_rate_penalty_leg         

        if self.cfg.num_agents > 1:
            # Multi Agent
            arm_rewards = common_rewards + arm_specific_rewards
            leg_rewards = common_rewards + leg_specific_rewards
            rewards = torch.stack([arm_rewards, leg_rewards], dim=-1) # [E, 2]

            # Update Prev Actions
            # NOTE: The previous action should be raw action, not scaled action.
            self.prev_actions = {k: v.clone() for k, v in self.actions.items()}
        else:
            # Single Agent
            rewards = common_rewards + arm_specific_rewards + leg_specific_rewards
            self.prev_actions = self.actions.clone()

        # Reward Info for logging
        self.extras["reward"] = {
            # ==========================================
            # Task Reward (+)
            # ==========================================
            "Task Reward / Common_Height": height_rewards,
            "Task Reward / Common_Flat"            : upright_rewards,
            "Task Reward / Common_Ang_Vel"         : ang_vel_rewards,
            "Task Reward / Leg_Single_Contact"     : single_contact_rewards,
            "Task Reward / Leg_Feet_Air_Time"      : air_time_rewards,
            "Diagnostics / Feet_Touchdown_Fraction": touchdown.float().mean(dim=-1),
            "Diagnostics / Feet_Touchdown_Air_Time_s": (last_air_time * touchdown).mean(dim=-1),
            "Task Reward / Leg_Linear_Velocity"    : lin_vel_rewards,
            # Raw arm tracking terms; their weights are the arm-only coefficients.
            "Task Reward / Arm_Linear_Velocity"    : lin_vel_rewards,
            "Task Reward / Arm_Ang_Vel"            : ang_vel_rewards,
            # "Task Penalty / Arm_Pose_Stand"        : arm_pose_stand_penalty,
            # "Task Reward / Arm_Ang_Momentum"       : ang_momentum_rewards,
            # "Diagnostics / Rel_Yaw_Momentum_Abs"   : rel_yaw_momentum.abs(),
            # Command-mode occupancy (raw intent).
            "Diagnostics / Mode_Stand"             : stand_cmd.float(),
            "Diagnostics / Mode_Turn"              : (~linear_cmd & yaw_cmd).float(),
            "Diagnostics / Mode_Backward"          : (self.command_intent[:, 0] < 0).float(),
            "Diagnostics / Mode_Arc"               : (linear_cmd & yaw_cmd).float(),

            # ==========================================
            # Task Penalty (-)
            # ==========================================
            "Task Penalty / Common_Termination": terminate_penalty,
            "Task Penalty / Common_Torso_Deviation": joint_deviation_penalty_torso,
            "Task Penalty / Arm_Deviation"         : joint_deviation_penalty_arm,
            "Task Penalty / Leg_Hip_XZ_Deviation"  : joint_deviation_penalty_hip_xz,
            "Task Penalty / Common_Ang_Vel_XY"     : ang_vel_xy_penalty,
            "Task Penalty / Common_Lin_Vel_Z"      : lin_vel_z_penalty,
            "Task Penalty / Arm_Joint_Limit"       : joint_limit_penalty_arm,
            "Task Penalty / Arm_Torque_Limit"      : joint_torque_limit_penalty_arm,
            "Task Penalty / Arm_Torque"            : joint_torque_penalty_arm,
            "Task Penalty / Arm_Vel"               : joint_vel_penalty_arm,
            "Task Penalty / Arm_Action_Rate"       : action_rate_penalty_arm,
            "Task Penalty / Leg_Support_XY"        : support_xy_penalty, 
            "Task Penalty / Leg_Joint_Limit"       : joint_limit_penalty_leg,
            "Task Penalty / Leg_Torque_Limit"      : joint_torque_limit_penalty_leg,
            "Task Penalty / Leg_Torque"            : joint_torque_penalty_leg,
            "Task Penalty / Leg_Vel"               : joint_vel_penalty_leg,
            "Task Penalty / Leg_Action_Rate"       : action_rate_penalty_leg,
        }
        
        return rewards  


    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._compute_intermediate_values()
        time_out = self.episode_length_buf >= self.max_episode_length - 1

        critical_contact_forces = self.contact_sensors.data.net_forces_w_history[:, :, self.denied_collision_link_ids]

        projected_gravity_x = self.projected_gravity[:, 0]
        projected_gravity_y = self.projected_gravity[:, 1]
        z_c = self.CoM[:, 2]

        died_fall   = z_c <= self.cfg.termination_height
        died_collision = torch.any(torch.any(torch.norm(critical_contact_forces, dim=-1) > 1.0, dim=-1), dim=-1)
        died_ang = torch.norm(self.root_ang_vel_b[:, :3], dim=-1) >= self.cfg.termination_ang_vel
        
        died = (died_fall & died_collision) | died_ang
        if self.cfg.collect_arl_metrics:
            self._collect_arl_metrics(died, time_out)
        return died, time_out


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
        # Pre-reset joint deviation from the default pose and joint velocity.
        default = self._robot.data.default_joint_pos
        def deviation(ids):
            return self.joint_pos[:, ids] - default[:, ids]
        def rms(x):
            return x.square().mean(-1).sqrt()
        arm_other = [(rms(deviation(ids)), rms(self.joint_vel[:, ids])) for ids in self.arl_arm_other_ids]
        momentum = self.compute_relative_yaw_momentum()
        values = {
            "command_world_xy": self.command_inputs_w[:, :2],
            # Body-frame command (vx, vy, yaw rate): constant within a command segment.
            "command_h": self.command_intent,
            "command_yaw_rate_rps": self.command_intent[:, 2],
            "yaw_rate_rps": self.root_ang_vel_w[:, 2],
            "rel_yaw_momentum": momentum.sum(dim=1),
            "rel_yaw_momentum_arms": momentum[:, self.arm_body_ids].sum(dim=1),
            "arm_joint_dev_max_rad": deviation(self.arm_all_joint_ids).abs().amax(dim=1),
            "vertical_velocity_mps": self.root_lin_vel_w[:, 2],
            "command_xy": self.command_inputs_yaw[:, :2],
            "velocity_xy": self.vel_yaw[:, :2],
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
            # Two-column entries are [left, right].
            "shoulder_pitch_dev_rad": deviation(self.arl_shoulder_pitch_ids),
            "shoulder_pitch_vel_rps": self.joint_vel[:, self.arl_shoulder_pitch_ids],
            "hip_pitch_dev_rad": deviation(self.arl_hip_pitch_ids),
            "hip_pitch_vel_rps": self.joint_vel[:, self.arl_hip_pitch_ids],
            "arm_other_dev_rms_rad": torch.stack([dev for dev, _ in arm_other], dim=-1),
            "arm_other_vel_rms_rps": torch.stack([vel for _, vel in arm_other], dim=-1),
            # Instantaneous RMS across all arm (shoulder/elbow/wrist) and torso joints.
            "arm_joint_dev_rms_rad": rms(deviation(self.arm_all_joint_ids)),
            "arm_joint_vel_rms_rps": rms(self.joint_vel[:, self.arm_all_joint_ids]),
            "torso_joint_dev_rms_rad": rms(deviation(self.torso_joint_ids)),
            "torso_joint_vel_rms_rps": rms(self.joint_vel[:, self.torso_joint_ids]),
            "waist_yaw_dev_rad": deviation(self.arl_waist_yaw_ids)[:, 0],
            "waist_yaw_vel_rps": self.joint_vel[:, self.arl_waist_yaw_ids[0]],
            "terminated": terminated,
            "timeout": timeout,
        }
        self.extras["arl_metrics"] = {key: value.detach().clone()
                                      for key, value in values.items()}

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES
        # Randomization by Event-based randomizer
        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)

        # Clear history for environments starting a new episode.
        for history in self._observation_history.values():
            history.reset(env_ids)
        if self._state_history is not None:
            self._state_history.reset(env_ids)

        # # Gait guidance (Phase scheduler)
        # self.phase[env_ids] = 0
        # self.phase_count[env_ids] = 0
        # self.update_phase_ids[env_ids] = False
        # self.command_count[env_ids] = 0
        # self.update_command_ids[env_ids] = False

        # Gait guidance (Foot state)
        self.foot_on_swing[env_ids] = 0
        self.foot_on_swing[env_ids, 0] = 1 # Initial swing feet is the left feet

        if self.cfg.num_agents > 1:
            # Multi Agent
            self.prev_actions["leg"][env_ids] = 0.0
            self.prev_actions["arm"][env_ids] = 0.0
        else:
            # Single Agent
            self.prev_actions[env_ids] = 0.0

        # Command resampling
        self.commands.reset(env_ids)

        self._compute_intermediate_values(env_ids)


    def _compute_intermediate_values(self, env_ids: torch.Tensor | None = None):
        i = env_ids if env_ids is not None else self._robot._ALL_INDICES
        # Root Pose & Velocity
        self.root_pos_w[i] = self._robot.data.root_pos_w[i]
        self.root_rot_w[i] = self._robot.data.root_quat_w[i]
        self.root_lin_vel_w[i] = self._robot.data.root_lin_vel_w[i] 
        self.root_ang_vel_w[i] = self._robot.data.root_ang_vel_w[i]
        self.root_lin_vel_b[i] = self._robot.data.root_lin_vel_b[i]
        self.root_ang_vel_b[i] = self._robot.data.root_ang_vel_b[i]
        self.vel_yaw[i] = quat_apply_inverse(yaw_quat(self.root_rot_w[i]), self.root_lin_vel_w[i, :3]) # robot yaw-frame

        # Center of Mass (CoM)
        self.CoM[i] = (self._robot.data.body_link_pos_w[i] * self.robot_mass[i].unsqueeze(-1)).sum(dim=1) / self.total_mass[i].unsqueeze(-1)
        
        # Heading
        forward_root_w = quat_apply(self._robot.data.root_quat_w[i], self.forward_vec[i])
        self.root_heading[i] = torch.atan2(forward_root_w[:, 1], forward_root_w[:, 0]).unsqueeze(-1)
        
        # Attitude
        self.projected_gravity[i] = self._robot.data.projected_gravity_b[i]
        
        # Joint Angle & Velocity
        self.joint_pos[i], self.joint_vel[i] = self._robot.data.joint_pos[i], self._robot.data.joint_vel[i]
        
        # Information related to Commands Tracking
        self._cache_commands(i)
        
        # Ilegal force (self-collision)
        self.illegal_force[i] = self.contact_sensors.data.net_forces_w[i][:, self.denied_collision_link_ids]
        self.illegal_leg_force[i] = self.contact_sensors.data.net_forces_w[i][:, self.denied_collision_link_leg_ids]
        self.illegal_arm_force[i] = self.contact_sensors.data.net_forces_w[i][:, self.denied_collision_link_arm_ids]

        # Feet Slide
        self.is_contacts[i] = self.contact_sensors.data.net_forces_w_history[i][:, :, self.ankle_contact_roll_link_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
        
        # Information related to Contact
        self.air_time[i] = self.contact_sensors.data.current_air_time[i][:, self.ankle_contact_roll_link_ids] # [Left, Right]
        self.contact_time[i] = self.contact_sensors.data.current_contact_time[i][:, self.ankle_contact_roll_link_ids] # [Left, Right]

        # # Gait guidance (Phase scheduler)
        # self.foot_pos_w[i] = self._robot.data.body_link_pos_w[i][:, self.ankle_x_link_ids] # [Left, Right]
        # self.foot_rot_w[i] = self._robot.data.body_link_quat_w[i][:, self.ankle_x_link_ids] # [Left, Right]
        # if env_ids is not None:
        #     # Update only reset env
        #     self.support_foot_pos[i] = self.foot_pos_w[i, 1, :3] # Left swing and Right support
        #     self.support_foot_rot[i] = self.foot_rot_w[i, 1, :4] # Left swing and Right support
        # else:
        #     # Only full progress env
        #     # Phase update signal
        #     self.phase += 1 / self.full_step_period
        #     self.phase_count += 1
        #     self.update_phase_ids = (self.phase_count >= self.full_step_period)
        #     # Step command update signal
        #     self.command_count += 1
        #     self.update_command_ids = (self.command_count >= self.step_period)
        #     # Schedule variables
        #     phase_update_mask = self.update_phase_ids.clone()
        #     command_update_mask = self.update_command_ids.clone()
        #     self.phase[phase_update_mask] = 0
        #     self.phase_count[phase_update_mask] = 0
        #     self.command_count[command_update_mask] = 0
        #     # Foot switching
        #     if torch.any(self.update_command_ids):
        #         # Switch the swing foot
        #         self.foot_on_swing[self.update_command_ids] = ~self.foot_on_swing[self.update_command_ids]
        #         # Switch the support foot
        #         left_support_mask  = (self.foot_on_swing[:, 0] == 0) 
        #         right_support_mask = (self.foot_on_swing[:, 1] == 0)
        #         # Envs which require left stance state
        #         left_combined_mask = self.update_command_ids & left_support_mask
        #         # Envs which require right stance state
        #         right_combined_mask = self.update_command_ids & right_support_mask
        #         # Update support foot pos and rot
        #         self.support_foot_pos[left_combined_mask]  = self.foot_pos_w[left_combined_mask, 0, :3]
        #         self.support_foot_rot[left_combined_mask]  = self.foot_rot_w[left_combined_mask, 0, :4]
        #         self.support_foot_pos[right_combined_mask] = self.foot_pos_w[right_combined_mask, 1, :3]
        #         self.support_foot_rot[right_combined_mask] = self.foot_rot_w[right_combined_mask, 1, :4]


        # Regularization Parameter
        self.out_of_limits_joint[i]  = -(self.joint_pos[i] - self._robot.data.soft_joint_pos_limits[i, :, 0]).clip(max=0.0) + \
                                        (self.joint_pos[i] - self._robot.data.soft_joint_pos_limits[i, :, 1]).clip(min=0.0)
        self.out_of_limits_torque[i] = (torch.abs(self._robot.data.applied_torque[i]) - self._robot.data.joint_effort_limits[i] * self.cfg.soft_torque_limit).clip(min=0.0)
        self.deviation_hip_xz[i]     = self.joint_pos[i][:, self.hip_xz_joint_ids] - self._robot.data.default_joint_pos[i][:, self.hip_xz_joint_ids]
        self.deviation_swing[i]      = self.joint_pos[i][:, self.swing_joint_ids] - self._robot.data.default_joint_pos[i][:, self.swing_joint_ids]
        self.deviation_arms[i]       = self.joint_pos[i][:, self.arm_all_joint_ids] - self._robot.data.default_joint_pos[i][:, self.arm_all_joint_ids]
        self.deviation_torso[i]      = self.joint_pos[i][:, self.torso_joint_ids] - self._robot.data.default_joint_pos[i][:, self.torso_joint_ids]
    

    def _cache_commands(self, i):
        """Copy the commander state used by observations, rewards and metrics."""
        self.command_inputs_b[i] = self.commands.command_b[i]
        self.command_inputs_w[i] = self.commands.command_w[i]
        self.command_inputs_yaw[i] = self.commands.command_yaw[i]
        self.command_intent[i] = self.commands.command_h[i]

    def _update_viz_data(self):
        H_z_b = self.compute_body_angular_momentum()
        shoulder_joint_pos = self.joint_pos[:, self.swing_joint_ids]

        extras = copy.deepcopy(self.extras)
        extras["viz_data"]["body_angular_momentum"] = H_z_b
        extras["viz_data"]["left_shoulder_joint_pos"] = shoulder_joint_pos[:, 0]
        extras["viz_data"]["right_shoulder_joint_pos"] = shoulder_joint_pos[:, 1]

        return extras

    def compute_relative_yaw_momentum(self):
        """Per-body world-z angular momentum about the whole-body CoM, rigid part removed.

        Returns (N, B); the sum over bodies is H_rel_z = (H_G - I_G @ w_pelvis)_z, so turning
        or translating the whole body (commanded yaw, heading correction) is not counted.
        Body i contributes I_i (w_i - w_p) + m_i r_i x (v_i - v_G - w_p x r_i).
        """
        data = self._robot.data
        m = self.robot_mass                                            # (N, B)
        p, v, w = data.body_com_pos_w, data.body_com_lin_vel_w, data.body_com_ang_vel_w
        M = m.sum(dim=1, keepdim=True)
        r = p - (m[..., None] * p).sum(dim=1, keepdim=True) / M[..., None]
        v_rel = v - (m[..., None] * v).sum(dim=1, keepdim=True) / M[..., None]
        R = matrix_from_quat(data.body_link_quat_w)
        I_local = self.robot_inertia
        I_w = R @ I_local @ R.transpose(-1, -2)                        # (N, B, 3, 3)
        w_p = data.root_ang_vel_w.unsqueeze(1)                         # (N, 1, 3)
        spin = (I_w @ (w - w_p).unsqueeze(-1)).squeeze(-1)
        orbit = torch.cross(r, m[..., None] * (v_rel - torch.cross(w_p.expand_as(r), r, dim=-1)), dim=-1)
        return (spin + orbit)[..., 2]

    def compute_body_angular_momentum(self):
        p_i_w = self._robot.data.body_com_pos_w          # body COM position
        v_i_w = self._robot.data.body_com_lin_vel_w      # body COM linear velocity
        w_i_w = self._robot.data.body_com_ang_vel_w      # body angular velocity

        m_i = self._robot.data.default_mass.to(self.device)
        I_i_local = self._robot.data.default_inertia.reshape(*self._robot.data.default_inertia.shape[:2], 3, 3).to(self.device)

        total_mass = torch.sum(m_i, dim=1, keepdim=True) # (N, 1)

        p_G_w = torch.sum(m_i[..., None] * p_i_w, dim=1) / total_mass  # (N, 3)
        v_G_w = torch.sum(m_i[..., None] * v_i_w, dim=1) / total_mass  # (N, 3)

        R_i_w = matrix_from_quat(self._robot.data.body_link_quat_w)  # (N, B, 3, 3)

        I_i_w = R_i_w @ I_i_local @ R_i_w.transpose(-1, -2)

        H_spin_w = torch.matmul(I_i_w, w_i_w.unsqueeze(-1)).squeeze(-1)  # (N, B, 3)

        r_i_G_w = p_i_w - p_G_w[:, None, :]       # (N, B, 3)
        v_i_G_w = v_i_w - v_G_w[:, None, :]       # optional but recommended

        H_orb_w = torch.cross(
            r_i_G_w,
            m_i[..., None] * v_i_G_w,
            dim=-1)  # (N, B, 3)
        
        H_G_w = torch.sum(H_spin_w + H_orb_w, dim=1)  # (N, 3)
        R_base_w = matrix_from_quat(self._robot.data.root_link_quat_w)  # (N, 3, 3)
        base_z_w = R_base_w[:, :, 2] # (N, 3)

        H_yaw_base = torch.sum(H_G_w * base_z_w, dim=-1) # (N,)

        return H_yaw_base


@torch.jit.script
def wrap_to_pi(angles):
    # torch.remainder keeps the result in [-pi, pi) for any input (TorchScript % is fmod).
    return torch.remainder(angles + torch.pi, 2 * torch.pi) - torch.pi

@torch.jit.script
def smooth_sqr_wave(phase):
    p = 2.*torch.pi*phase
    eps = 0.2
    return torch.sin(p) / torch.sqrt(torch.sin(p)**2. + eps**2.)