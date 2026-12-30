# solution.md — G1 Dangling Task-space 추종 환경: 최종안 v4 (코드 포함)

상태: **FINAL DRAFT v4 (코드 확정안, 아직 적용 안 함).**
- S1~S8 답변을 반영해 전체 코드를 작성했습니다.
- 코드 수정 승인이 나면 그대로 적용하고 스모크 테스트까지 진행합니다(R9).
- 해석이 필요했던 항목은 "해석 확인"에 따로 적었습니다. 다르면 코멘트로 알려 주세요.

---

## Conclusion

- `src/spinal/envs/G1/G1_spinal/`을 **jig에 매달린 G1의 task-space 추종 환경**(`G1-spinal`)으로 다시 작성합니다.
  - 매달기 `suspension_mode`: **`"force"`(기본)** = torso 어깨 높이 2점 스프링-댐퍼 + 체중 feed-forward. x/y/z 축마다 한 줄씩 작성해 주석 처리로 축을 끌 수 있습니다. `"ball"` = 머리 위 spherical joint.
  - 명령: `q*` 관절 random walk(soft limit 범위, 경계에서 반사, 좁은 관절은 변화량 추가 제한) → pytorch_kinematics FK → pelvis frame 34차원.
  - Curriculum: `resampling_time_range`와 `command_speed_limit`을 cfg에 entry 하나씩 둡니다. 한 줄 블록을 주석 처리하면 해당 curriculum이 꺼집니다. 중력 curriculum은 주석으로만 둡니다.
  - 행동: **관절별 action scale** = default에서 soft limit까지의 큰 쪽 margin. PD 목표는 soft limit으로 clamp. squash 없음.
  - 보상: 추종 항은 `exp(-err²/σ²)`이며 σ는 보상 선언 줄에 숫자로 직접 씁니다(위치 `0.1**2`, 자세 `0.5**2`). 정규화 항은 선형. self-collision은 event on/off(−1/0) 페널티.
- 기존 코드 구조와 관례(G1 gait env 메서드 구성, `w_*` 가중치, `extras["reward"]`)를 그대로 따릅니다. 헬퍼 함수를 늘리거나 매크로 상수를 쓰지 않습니다.

## 해석 확인 (다르면 알려 주세요)

1. **S4 "overflow 형태"** = 경계를 넘은 양만큼 안쪽으로 되돌리는 **반사**로 해석했습니다. 예: hi를 0.1 넘으면 hi − 0.1.
   - wrap-around(상한을 넘으면 하한으로 이동)는 명령이 관절 가동 범위 전체를 한 번에 건너뛰므로 제외했습니다.
   - 좁은 관절 추가 제한: 1회 변화량 ≤ `min(command_speed_limit, 0.5 × 관절 명령 폭)`. ankle_roll은 0.236 rad로 제한되고, 나머지 관절은 0.5보다 넓어 영향이 없습니다.
2. **S6** = 관절마다 action scale이 다른 것이 맞습니다. `scale_j = max(d−, d+)`(대칭)입니다. v3의 "방향별 비대칭 scale"은 이 정의와 달라서 뺐습니다.
   - 좁은 쪽(예: hip_roll 안쪽 0.35 rad)은 |a| < 1에서 soft limit에 닿고, PD 목표는 soft limit으로 clamp됩니다.
3. **S5** curriculum을 끄면 commands cfg의 고정값을 씁니다: `resampling_time_range = (2.0, 3.0)`, `command_speed_limit = 0.3`(원래 제안값). 둘 다 켜면 시작 시점에 curriculum 시작값으로 덮어씁니다.
4. **S7** self-collision = contact sensor history(3 substep) 안에서 어느 링크든 접촉 힘 > 1 N이면 1, 아니면 0. 페널티 `−w_self_collision × event`, `w_self_collision = 1.0`.
5. **실행 기본값**: 이 환경은 단일 에이전트이므로 `spinal/main/{train,play}.py`의 기본 `--algorithm`을 `PPO`, `--model`을 `MLP`로 바꿉니다. 기존 기본값 MAPPO/Shared로는 실행되지 않습니다.
6. **play cfg**는 curriculum을 끄고 최종 난이도 `(0.5, 1.0)` s, `0.5` rad를 씁니다.

## Logic

### 매달기
- **force 모드**(기본):
  - 스프링 점: `torso_link` 로컬 (0, ±0.10, 0.25)(어깨 관절 높이).
  - 점마다 `F = Kp(p0 − p) − Kd v (+ Mg/2 ẑ)`. Kp = 5000 N/m, Kd = 570 N·s/m.
  - 목표점 `p0`는 reset 시 root pose(쓰기 직후 갱신되는 `root_link_pose_w`)와 torso offset(pk FK, default 자세)으로 계산합니다.
  - 적용은 `instantaneous_wrench_composer.add_forces_and_torques(..., is_global=True)`로 매 substep 합니다.
    - permanent composer는 링크 pose를 episode reset 때만 갱신해서, 매 step 바뀌는 global 힘을 잘못 변환합니다.
    - instantaneous composer는 `write_data_to_sim`마다 reset되므로 매 substep 최신 pose를 씁니다.
  - 토크는 **torso CoM 기준으로 직접 계산**해 넘깁니다.
    - PhysX는 위치를 주지 않은 힘을 CoM에 적용합니다.
    - Isaac Lab의 `positions` 경로(`utils/warp/kernels.py:310`)는 global 위치를 링크 frame으로 회전하지 않은 채 로컬 힘과 외적하므로 사용하지 않습니다.
  - 축 끄기: `jig_force[..., 0/1/2] = ...` 세 줄 중 하나를 주석 처리하면 그 축이 자유가 됩니다.
    - z 줄에는 체중 feed-forward도 들어 있습니다. z를 끄면 중력 보상도 사라집니다.
- **ball 모드**:
  - kinematic·충돌 없는 `Anchor` + `UsdPhysics.SphericalJoint`(Anchor ↔ `torso_link` 로컬 (0.0039635, 0, 0.45)).
  - x = 0.0039635는 waist joint의 x offset을 상쇄해 pivot이 골반 원점 바로 위에 오게 합니다. 그래서 yaw 랜덤화 후에도 joint 위반이 없습니다.
- `Diagnostics / Jig_Error_m`: force 모드는 스프링 점 오차, ball 모드는 pivot–anchor 거리.

### 명령 / curriculum
- `q*` ∈ `[default − r·d−, default + r·d+]`(r = `command_range_ratio` = 1.0 → soft limit 전체).
- 재샘플: `q* += U(−1,1)·step_limit`, 그다음 반사. `step_limit = min(command_speed_limit, 0.5·폭)`.
- FK는 reset/재샘플된 env에서만 계산합니다.
- curriculum(학습 timesteps 기준):
  - `resampling_time_range` (3,4) → (0.5,1) s, linear.
  - `command_speed_limit` 0.05 → 0.5, `step` 스케줄, 임계값 0.1~0.9 → 0.05 단위 10단계.
  - attr_path는 `cfg/commands/...`입니다. `Env.__init__` 시점에는 `self.commands`가 아직 없기 때문입니다.

### 관측 / 상태 / 보상 / 종료
- actor 109 × 5 = 545, critic 199 × 5 = 995(구성은 v3와 같음). train.py가 state_space를 보고 `async_actor_critic=True`를 자동으로 켭니다.
- FK 검증: 첫 physics step 후 `_get_dones`에서 한 번 `FK(측정 q)`와 시뮬레이터 링크 pose(pelvis frame)를 비교합니다. 위치 1e-3 m, 자세 1e-2 rad를 넘으면 `RuntimeError`.
  - 시뮬레이터 초기화 직후에는 링크 pose 버퍼가 아직 유효하지 않을 수 있어서, 첫 step 이후에 검사합니다.
- 종료 없음, 10 s time-out.

---

## pytorch_kinematics 설치 (사용자가 직접)

```bash
conda activate isaaclab
pip install pytorch-kinematics==0.10.0
pip show pytorch-kinematics          # Version: 0.10.0
```
dry-run 결과: `pytorch_kinematics-0.10.0`, `arm_pytorch_utilities-0.5.0`, `pytorch-seed-0.2.0`만 추가되고, torch/numpy는 바뀌지 않습니다.

---

## Code

### 1. `src/spinal/envs/G1/G1_spinal/commands.py` (전면 교체)

```python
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
    """Random-walk joint target q*; the command is FK(q*) in the pelvis frame."""

    num_envs: int = 1
    """Number of environments (set by the env)."""

    step_dt: float = 0.02
    """Policy step in seconds (set by the env)."""

    resampling_time_range: tuple[float, float] = (2.0, 3.0)
    """Hold time of one command (s). Fixed value when its curriculum is commented out."""

    command_speed_limit: float = 0.3
    """Max per-joint change of q* at one resample (rad). Fixed value when its curriculum is commented out."""

    command_range_ratio: float = 1.0
    """Fraction of the default-to-soft-limit margin that q* may use."""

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
    q* starts at the default pose and random-walks at every resample; overflow past a bound is reflected back.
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
        self.q_star = self.q_default.clone()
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
        """Restart q* from the default pose for the given envs."""
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        self.q_star[env_ids] = self.q_default[env_ids]
        self.pos_b[env_ids], self.quat_b[env_ids] = self.forward_kinematics(self.q_star[env_ids])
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
        q = self.q_star[env_ids] + (2.0 * torch.rand_like(low) - 1.0) * step_limit
        # Reflect the overflow back inside the range (step <= half the range, so one reflection is enough)
        q = torch.where(q > high, 2.0 * high - q, q)
        q = torch.where(q < low, 2.0 * low - q, q)
        self.q_star[env_ids] = q
        self.pos_b[env_ids], self.quat_b[env_ids] = self.forward_kinematics(q)
        self.time_left[env_ids] = torch.empty(len(env_ids), device=self.device).uniform_(*self.cfg.resampling_time_range)
        self.command_counter[env_ids] += 1

    def forward_kinematics(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pelvis-frame positions (N, 6, 3) and unique quaternions (N, 6, 4) of the tracked links for sim-order q."""
        frames = self.chain.forward_kinematics(q[:, self.pk_joint_ids])
        matrix = torch.stack([frames[name].get_matrix() for name in self.body_names], dim=1)  # (N, 6, 4, 4)
        return matrix[..., :3, 3], quat_unique(quat_from_matrix(matrix[..., :3, :3]))
```

### 2. `src/spinal/envs/G1/G1_spinal/G1_spinal_env_cfg.py` (전면 교체)

```python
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
    decimation = 4
    observation_history_length: int = 5  # Number of policy observations, including the current step.
    state_history_length: int = 5  # Number of critic states, including the current step.

    ## ========== Single Agent Setting ========== ##
    action_space = 23
    num_agents = 1
    # Per-joint action scale = this factor x the larger default-to-soft-limit margin (computed in the env)
    action_scale_factor = 1.0

    ## ==================== Reward Shaping ==================== ##
    # Task-space tracking rewards
    w_track_hand_pos:     float = 1.0
    w_track_hand_rot:     float = 1.0
    w_track_elbow_pos:    float = 1.0
    w_track_foot_pos:     float = 1.0
    w_track_foot_rot:     float = 1.0

    # Regularization penalties
    w_limits:             float = 10.0
    w_joint_torque_limit: float = 1.0e-5
    w_joint_torque:       float = 1.0e-7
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
                           start_value=(3.0, 4.0), end_value=(0.5, 1.0), schedule="linear"),
        # Per-resample joint step: 0.05 -> 0.5 rad in ten 0.05 rad levels
        CurriculumParamCfg(name="command_speed_limit",
                           attr_path="cfg/commands/command_speed_limit",
                           start_value=0.05, end_value=0.5, schedule="step",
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
        # Critic frame: actor frame + (q* - default, q* - q) 2 x 23 + limb poses 34 + limb errors 10.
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
```

### 3. `src/spinal/envs/G1/G1_spinal/G1_spinal_env.py` (전면 교체)

```python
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

        # Per-joint action scale: the larger default-to-soft-limit margin of each joint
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
                self.commands.q_star - self._robot.data.default_joint_pos,  # [E, 23]
                self.commands.q_star - self.joint_pos,                      # [E, 23]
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
            fk_pos, fk_quat = self.commands.forward_kinematics(self.joint_pos)
            pos_gap = torch.norm(fk_pos - self.limb_pos_b, dim=-1).max().item()
            rot_gap = quat_error_magnitude(fk_quat.reshape(-1, 4), self.limb_quat_b.reshape(-1, 4)).max().item()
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

        # Limb poses in the pelvis frame: hand L/R, elbow L/R, foot L/R
        root_pos = self._robot.data.root_link_pos_w[i].unsqueeze(1).repeat(1, 6, 1)
        root_quat = self._robot.data.root_link_quat_w[i].unsqueeze(1).repeat(1, 6, 1)
        limb_pos_b, limb_quat_b = subtract_frame_transforms(root_pos.reshape(-1, 3), root_quat.reshape(-1, 4),
                                                            self._robot.data.body_link_pos_w[i][:, self.limb_body_ids].reshape(-1, 3),
                                                            self._robot.data.body_link_quat_w[i][:, self.limb_body_ids].reshape(-1, 4))
        self.limb_pos_b[i] = limb_pos_b.reshape(-1, 6, 3)
        self.limb_quat_b[i] = quat_unique(limb_quat_b).reshape(-1, 6, 4)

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
```

### 4. `src/spinal/envs/G1/G1_spinal/__init__.py` (play entry만 변경)

```python
gym.register(
    id="G1-spinal-play",
    entry_point=f"{__name__}.G1_spinal_env:G1SpinalEnv",
    disable_env_checker=True,
    kwargs={
        # Environment-Specific Entry Point for Env Cfg Class
        "env_cfg_entry_point": f"{__name__}.G1_spinal_env_cfg:G1SpinalPlayEnvCfg",   # was G1SpinalEnvCfg
        "rl_ppo_cfg_entry_point": f"{__name__}.cfg:ppo_cfg.yaml",
        "rl_mappo_cfg_entry_point": f"{__name__}.cfg:mappo_cfg.yaml",
    }
)
```

### 5. `cfg/ppo_cfg.yaml` 44행, `cfg/mappo_cfg.yaml` 46행

```yaml
    directory: "g1_spinal"   # was "g1_gait"
```
`models.squashed: False`는 유지합니다. `async_actor_critic`은 train.py가 state_space를 보고 자동으로 True로 바꿉니다.

### 6. `src/spinal/main/train.py`, `src/spinal/main/play.py`

| 파일:행 | 이전 | 변경 |
|---|---|---|
| `train.py:33` | `default="G1-gait"` | `default="G1-spinal"` |
| `train.py:41` | `default="MAPPO"` | `default="PPO"` |
| `train.py:47` | `default="Shared"` | `default="MLP"` |
| `train.py:66` | `import nominal_policy.envs` | `import spinal.envs` |
| `play.py:19` | `default="G1-gait-play"` | `default="G1-spinal-play"` |
| `play.py:24` | `default="MAPPO"` | `default="PPO"` |
| `play.py:30` | `default="Shared"` | `default="MLP"` |
| `play.py:59` | `import nominal_policy.envs` | `import spinal.envs` |

ARL 관련 코드(`nominal_policy.arl` import, `G1-gait` 전용 분기)는 그대로 둡니다.

### 7. `pyproject.toml`

```toml
dependencies = [
    "onnx",
    "onnxruntime",
    "pytorch-kinematics==0.10.0",
]
```

---

## 스모크 테스트 계획 (승인 후, pytorch-kinematics 설치 후)

```bash
cd /home/oksusu/Repos/SPINAL
python src/spinal/main/train.py --task G1-spinal --num_envs 64 --train-steps 48      # force mode
# ball mode: suspension_mode="ball"로 바꿔 한 번 더 실행
```

확인 항목:
- import와 gym 등록
- FK 검증 통과
- obs 545 / state 995
- 보상·관측에 NaN이 없는지
- `Jig_Error_m` 크기(force: cm 이하, ball: mm 이하)
- self-collision 비율
- curriculum 값 로그

`--train-steps`는 rollouts(24)의 배수여야 합니다. 본 학습은 별도 승인 후 진행합니다.

## 알려진 한계 / 검증할 위험
- **ball 모드**: articulation 밖 spherical joint를 env_0에 만든 뒤 `replicate_physics=True`로 clone합니다. 이 joint가 모든 env에 복제되는지, `/World/envs/env_0/Robot/torso_link` prim 경로가 맞는지는 스모크 테스트로 확인합니다. 실패하면 대안(env별 joint 직접 생성 또는 `replicate_physics=False`)을 보고하겠습니다.
- **reset 직후 1 step**: 링크 pose 버퍼가 갱신되기 전이라, critic의 limb pose·오차 값이 이전 episode 값입니다. 기존 gait env와 같은 동작입니다.
- **초기 탐색 노이즈**: 관절별 scale이 최대 2.8 rad이고 초기 std가 1이라, 초기 움직임이 거칠 수 있습니다(v3 분석 참고).
- AISL-RL `schedules.linear`의 warmup 무시 버그는 그대로 둡니다(warmup을 쓰지 않음).
