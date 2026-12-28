
from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.utils import configclass
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.envs.common import ViewerCfg
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG, GREEN_ARROW_X_MARKER_CFG

from .commands import BodyVelocityCommandCfg
from lib.env.G1.base.G1_base_env_cfg import G1BaseEnvCfg
from lib.utils.plot_utils import PNGSavePlotter

# Training Environment
@configclass
class G1GaitEnvCfg(G1BaseEnvCfg):
    ## ==================== Environment parameters ==================== ##
    episode_length_s = 10.0
    sim_dt = 1/200
    decimation = 4
    observation_history_length: int = 5  # Number of policy observations, including the current step.
    state_history_length: int = 5  # Number of critic states, including the current step.

    collect_arl_metrics: bool = False

    ## ========== Multi Agent Setting =========== ##
    possible_agents = ["arm", "leg"]
    # Match the configured G1 articulation with 23 movable joints.
    action_space = {"arm": 11, "leg": 12}
    num_agents = 2
    action_scale_factor = {"arm": [0.5, ()], 
                           "leg": [0.5, ()]}

    ## ========== Single Agent Setting ========== ##  
    # action_space = 23
    # num_agents = 1
    # action_scale_factor = 0.5

    ## ==================== Reward Shaping ==================== ##
    # Common rewards
    w_upright:            float = 2.0
    w_track_height :      float = 1.0
    w_ang_vel_xy:         float = 0.1
    w_lin_vel_z:          float = 0.1
    w_termination:        float = 200

    # Arm rewards
    w_deviation_arm:     float = 0.1
    w_limits:            float = 10.0
    w_joint_torque_limit: float = 1.0e-5
    w_joint_torque:       float = 1.0e-7
    w_joint_vel:          float = 1.0e-4
    w_deviation_torso:   float = 0.1
    w_action_rate:       float = 0.1

    # Arm-specific coefficients (ARL v4 trial_000 values).
    # Scales multiply the shared penalty weights for the arm agent only.
    w_arm_action_rate_scale:  float = 1.0
    w_arm_joint_vel_scale:    float = 1.0
    w_arm_joint_torque_scale: float = 1.0
    # Arm-agent copies of the leg tracking rewards.
    w_arm_track_lin_vel:      float = 0.0
    w_arm_track_ang_vel:      float = 1.0
    # Arm pose penalty under a stand-still command: -mean_j Huber(dev_j / scale), arm joints only.
    w_arm_pose_stand:         float = 0.5
    arm_pose_stand_scale:     float = 0.25  # [rad]
    # Indirect arm-swing coordination for straight translation (no yaw command):
    # exp(-(H_rel_z / scale)^2), H_rel_z = whole-body yaw angular momentum about the CoM
    # minus the rigid-body part at the pelvis angular velocity.
    w_arm_ang_momentum:       float = 0.3
    ang_momentum_scale:       float = 1.4   # [kg m^2/s]

    # Leg rewards
    w_track_lin_vel: float = 6.0
    w_support_xy:     float = 0.0
    w_deviation_hip:     float = 0.1
    # Yaw-rate tracking: exp(-((wz_cmd - wz) / yaw_rate_kernel)^2), body-frame command.
    w_track_ang_vel: float = 4.0
    # w_limits
    # w_joint_torque_limit
    # w_joint_torque
    # w_joint_vel
    w_single_contact:     float = 0.4
    w_feet_air_time:      float = 6.0
    # w_ation_rate
    
    termination_height: float = 0.35
    termination_gravity: float = 0.8
    termination_ang_vel: float = 20.0

    # ===== Gait guidance ===== #
    time_period = 0.35
    z_c = 0.75
    single_contact_window = 0.3     # [s] duration for full single-support reward
    air_time_threshold = 0.65       # [s] target swing duration

    ## ============== Self collision =============== ##
    allowed_collision_bodies = ["left_ankle_pitch_link",
                                "left_ankle_roll_link",
                                "right_ankle_pitch_link",
                                "right_ankle_roll_link"]

    # Commander
    commands: BodyVelocityCommandCfg = BodyVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(4.0, 5.0),
        prob_standing_envs=0.15,  # train stand-still commands too
        prob_heading_envs=0.0,
        heading_command=False,
        heading_control_stiffness=0.0,
        # Mode mixture: stand 0.15, turn 0.10, backward 0.10, backward arc 0.05,
        # forward arc 0.15, forward straight (remainder) 0.45.
        prob_turn_envs=0.10,
        prob_backward_envs=0.10,
        prob_backward_arc_envs=0.05,
        prob_forward_arc_envs=0.15,
        lin_vel_x_backward=(-0.7, -0.3),
        yaw_rate_abs=(0.3, 0.8),
        arc_speed_max=1.0,
        # Body-frame (vx, vy, wz); lateral speed is capped at 0.5 m/s.
        ranges=BodyVelocityCommandCfg.Ranges(
            lin_vel_x=(0.4, 1.2), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-0.0, 0.0), heading=(0.0, 0.0)
        ),
    )

    # visualization
    goal_vel_visualizer_cfg: VisualizationMarkersCfg = GREEN_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/velocity_goal"
    )
    current_vel_visualizer_cfg: VisualizationMarkersCfg = BLUE_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/velocity_current"
    )
    goal_ang_vel_visualizer_cfg: VisualizationMarkersCfg = GREEN_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/angular_velocity_goal"
    )
    current_ang_vel_visualizer_cfg: VisualizationMarkersCfg = BLUE_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/angular_velocity_current"
    )

    # Set the scale of the visualization markers
    goal_vel_visualizer_cfg.markers["arrow"].scale = (0.3, 0.3, 0.3)
    current_vel_visualizer_cfg.markers["arrow"].scale = (0.3, 0.3, 0.3)
    goal_ang_vel_visualizer_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)
    current_ang_vel_visualizer_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)

    def _update_history_spaces(self):
        observation_length = self.observation_history_length
        state_length = self.state_history_length
        if type(observation_length) is not int or observation_length < 1:
            raise ValueError("observation_history_length must be a positive integer.")
        if type(state_length) is not int or state_length < 1:
            raise ValueError("state_history_length must be a positive integer.")

        # Each frame has 12 shared values plus position, velocity, and action per joint.
        if self.num_agents > 1:
            self.observation_space = {
                agent: observation_length * (12 + 3 * action_dim) for agent, action_dim in self.action_space.items()
            }
            # The critic also observes base height and receives features for all joints.
            state_dim = 13 + 3 * sum(self.action_space.values())
            self.state_space = {agent: state_length * state_dim for agent in self.possible_agents}
        else:
            self.observation_space = observation_length * (12 + 3 * self.action_space)
            self.state_space = 0

    def __post_init__(self):
        super().__post_init__()
        self._update_history_spaces()
        # Spawn 2 cm above the default height: teleporting a robot whose feet touch the ground
        # can launch it on the first step (stale contact state); a short drop avoids this.
        self.events.reset_base.params["pose_range"]["z"] = (0.02, 0.02)
        self.events.push_robot.interval_range_s = (4.0, 5.0)
        self.events.push_robot.params["velocity_range"] = {
            "x": (-0.5, 0.5), 
            "y": (-0.5, 0.5), 
            "roll": (-2.5, 2.5), 
            "pitch": (-2.5, 2.5)
        }

# Eveluation Envrironment
@configclass
class G1GaitPlayEnvCfg(G1GaitEnvCfg):
    def __post_init__(self):
        super().__post_init__()
    
        # viewer
        self.viewer = ViewerCfg(
            origin_type="asset_root",
            asset_name="robot",
            env_index=0,
            eye=(0.0, 3.0, 0.5),
            lookat=(0.0, 0.0, 0.0)
        )

        self.scene.num_envs = 1

        self.plotter = PNGSavePlotter

        self.viz_data = {
            "body_angular_momentum": 0.0,
            "left_shoulder_joint_pos": 0.0,
            "right_shoulder_joint_pos": 0.0,}

        self.events.push_robot.params["velocity_range"] = {
            "x": (-0.5, 0.5),
            "y": (-0.5, 0.5),
            "roll": (-4.0, 4.0),
            "pitch": (-4.0, 4.0)
        }
