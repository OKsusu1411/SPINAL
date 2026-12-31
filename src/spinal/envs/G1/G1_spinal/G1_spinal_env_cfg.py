from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.envs.common import ViewerCfg

from lib.curriculum import CurriculumManagerCfg, CurriculumParamCfg
from .commands import LimbPoseCommandCfg
from ..G1_base.G1_base_env_cfg import G1BaseEnvCfg

# Training Environment
@configclass
class G1SpinalEnvCfg(G1BaseEnvCfg):
    ## ==================== Environment parameters ==================== ##
    episode_length_s = 10.0
    sim_dt = 1/200
    decimation = 2
    observation_history_length: int = 5  # Number of policy observations, including the current step.
    state_history_length: int = 5  # Number of critic states, including the current step.

    ## ========== Single Agent Setting ========== ##
    action_space = 23
    num_agents = 1
    # Per-joint action scale = this factor x the larger default-to-soft-limit margin (computed in the env)
    action_scale_factor = 1.0

    ## ==================== Reward Shaping ==================== ##
    # Task-space tracking rewards
    w_track_hand_pos:     float = 2.0
    w_track_hand_rot:     float = 2.0
    w_track_elbow_pos:    float = 2.0
    w_track_foot_pos:     float = 2.0
    w_track_foot_rot:     float = 2.0

    # Regularization penalties
    w_limits:             float = 10.0
    w_joint_torque_limit: float = 1.0e-5
    w_joint_torque:       float = 1.0e-5
    w_joint_vel:          float = 1.0e-4
    w_action_rate:        float = 0.1
    w_self_collision:     float = 1.0

    # Contact force that counts as a self-collision event [N]
    self_collision_force: float = 1.0

    ## ==================== Suspension (jig) ==================== ##
    # "force": two spring-damper hangers on the torso. "ball": spherical joint above the CoM.
    suspension_mode: str = "force"
    # Pelvis height at reset [m]
    root_height: float = 1.5
    # force mode: hanger points in the torso_link frame (shoulder joint height) and per-point gains
    jig_points: list[list[float]] = [[0.0, 0.10, 0.25], [0.0, -0.10, 0.25]]
    jig_kp: float = 5000.0   # [N/m]
    jig_kd: float = 570.0    # [N s/m], about critical for half of the robot mass
    
    # ball mode: pivot in the torso_link frame; x cancels the waist offset so the pivot sits above the pelvis origin
    ball_pivot: list[float] = [0.0039635, 0.0, 0.45]

    # Gravity curriculum target (enable with its curriculum entry and the block in _pre_physics_step)
    # gravity_scale: float = 0.0

    # sensor (self-collision only: there is no ground)
    contact_forces = ContactSensorCfg(prim_path="/World/envs/env_.*/Robot/.*",
                                      history_length=3,
                                      track_air_time=False)

    # ball mode anchor (kinematic, no collision)
    anchor: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Anchor",
        spawn=sim_utils.SphereCfg(
            radius=0.02,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.8, 0.8)),
        ),
    )

    # Commander
    commands: LimbPoseCommandCfg = LimbPoseCommandCfg()

    # Curriculum (training-progress based). Comment out an entry to keep its commands-cfg value fixed.
    curriculum: CurriculumManagerCfg = CurriculumManagerCfg(params=[
        # Command hold time: (3, 4) s -> (0.5, 1) s
        CurriculumParamCfg(name="resampling_time",
                           attr_path="cfg/commands/resampling_time_range",
                           start_value=(3.0, 4.0), end_value=(0.1, 0.3), schedule="linear"),
        # Per-resample joint step: 0.05 -> 0.5 rad in ten 0.05 rad levels
        CurriculumParamCfg(name="command_speed_limit",
                           attr_path="cfg/commands/command_speed_limit",
                           start_value=0.05, end_value=0.2, schedule="step",
                           schedule_kwargs={"steps": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]}),
        # Gravity 0 -> 1 g; only meaningful while suspended (free fall carries no joint load)
        # CurriculumParamCfg(name="gravity_scale",
        #                    attr_path="cfg/gravity_scale",
        #                    start_value=0.0, end_value=1.0, schedule="linear"),
    ])

    # visualization
    target_frame_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(
        prim_path="/Visuals/Command/limb_target"
    )
    current_frame_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(
        prim_path="/Visuals/Command/limb_current"
    )
    elbow_target_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/elbow_target",
        markers={"sphere": sim_utils.SphereCfg(
            radius=0.025, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)))},
    )

    def _update_history_spaces(self):
        observation_length = self.observation_history_length
        state_length = self.state_history_length
        if type(observation_length) is not int or observation_length < 1:
            raise ValueError("observation_history_length must be a positive integer.")
        if type(state_length) is not int or state_length < 1:
            raise ValueError("state_history_length must be a positive integer.")

        # Actor frame: command 34, gravity 3, angular velocity 3, joint pos/vel/prev action 3 x 23.
        self.observation_space = observation_length * (40 + 3 * self.action_space)
        # Critic frame: actor frame + (q_start - default, q_start - q) 2 x 23 + limb poses 34 + limb errors 10.
        self.state_space = state_length * (84 + 5 * self.action_space)

    def __post_init__(self):
        super().__post_init__()
        self._update_history_spaces()
        # Hang the pelvis at root_height; only yaw is randomized at reset (base EventCfg)
        self.robot.init_state.pos = (0.0, 0.0, self.root_height)
        # Ball anchor above the pelvis origin; 0.044 m is the waist_yaw_joint height above the pelvis (URDF)
        self.anchor.init_state.pos = (0.0, 0.0, self.root_height + 0.044 + self.ball_pivot[2])
        # Marker sizes: target frames larger than current frames
        self.target_frame_visualizer_cfg.markers["frame"].scale = (0.12, 0.12, 0.12)
        self.current_frame_visualizer_cfg.markers["frame"].scale = (0.06, 0.06, 0.06)

# Eveluation Envrironment
@configclass
class G1SpinalPlayEnvCfg(G1SpinalEnvCfg):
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

        # Final curriculum level without curriculum
        self.curriculum = None
        self.commands.resampling_time_range = (0.5, 1.0)
        self.commands.command_speed_limit = 0.5
