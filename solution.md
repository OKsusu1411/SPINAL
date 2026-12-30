# solution.md — G1-spinal 환경 메커니즘 (적용된 코드 기준)

상태: v5 코드가 적용되어 있고 스모크 테스트를 통과했습니다(맨 아래 참고). 이 문서는 env 코드가 **무엇을 계산하는지**를 수식으로 정리합니다.

파일:
- `src/spinal/envs/G1/G1_spinal/commands.py` — 명령 생성기 `LimbPoseCommand`
- `src/spinal/envs/G1/G1_spinal/G1_spinal_env.py` — 환경 `G1SpinalEnv`
- `src/spinal/envs/G1/G1_spinal/G1_spinal_env_cfg.py` — 설정 `G1SpinalEnvCfg`

---

## Conclusion

- 바닥 없이 jig에 매달린 G1(23 DoF)이 관절 PD 목표로 **pelvis frame의 손·팔꿈치·발 목표 pose**를 추종합니다.
- 목표 pose는 관절 공간 random walk $q^{\text{start}}$의 FK입니다. 따라서 목표는 항상 기구학적으로 도달 가능합니다.
- 한 policy step의 흐름은 아래와 같습니다.

$$
a_t \;\xrightarrow{\;\text{scale}\;}\; q^{\text{tgt}}_t \;\xrightarrow{\;\text{PD}\times 4\;}\; q_{t+1} \;\xrightarrow{\;\text{FK}\;}\; (p_i, \mathbf{q}_i)_{t+1} \;\xrightarrow{\;\text{vs}\;\text{FK}(q^{\text{start}})\;}\; r_t
$$

## Logic

### 0. 기호와 시간

| 기호 | 의미 | 값 |
|---|---|---|
| $\Delta t_{\text{sim}}$ | physics step | $1/200$ s |
| $N_{\text{dec}}$ | decimation | 4 |
| $\Delta t$ | policy step $= N_{\text{dec}}\,\Delta t_{\text{sim}}$ | 0.02 s |
| $T_{\text{ep}}$ | episode 길이 | 10 s (500 step) |
| $q, \dot q \in \mathbb{R}^{23}$ | 측정 관절각·속도(시뮬레이터 순서) | |
| $q^{d}$ | default 관절각 | |
| $[q^{\text{lo}}, q^{\text{hi}}]$ | soft limit (URDF 범위의 90%) | |
| $i \in \{1..6\}$ | 추적 링크: hand L/R, elbow L/R, foot L/R | |
| $\mathcal{R} = \{1,2,5,6\}$ | 자세를 추적하는 링크(hand, foot) | |
| $(p, \mathbf{q})$ | 위치, 쿼터니언 $(w,x,y,z)$ | |
| ${}^{B}(\cdot)$, ${}^{W}(\cdot)$ | pelvis(root) frame, world frame | |

한 env step의 순서(AISL-RL `Env.step`):

$$
\texttt{\_pre\_physics\_step} \to \big[\texttt{\_apply\_action} \to \text{sim step}\big]^{\times 4} \to \text{curriculum} \to \texttt{\_get\_dones} \to \texttt{\_get\_rewards} \to \texttt{\_reset\_idx} \to \texttt{commands.update} \to \texttt{\_get\_observations},\ \texttt{\_get\_states}
$$

---

### 1. 명령 생성 (`commands.py`)

#### 1.1 명령 범위 (`commands.py:67-68`)

관절별로 default에서 soft limit까지의 여유를 비율 $r$(`command_range_ratio` = 1.0)만큼 씁니다.

$$
q^{\text{cmd,lo}} = q^{d} - r\,(q^{d} - q^{\text{lo}}), \qquad
q^{\text{cmd,hi}} = q^{d} + r\,(q^{\text{hi}} - q^{d})
$$

$r = 1$이면 명령 범위는 soft limit 전체입니다.

#### 1.2 Random walk와 반사 (`commands.py:103-114`)

재샘플마다 관절별 최대 변화량을 정합니다. 좁은 관절은 범위의 절반 $\rho = 0.5$(`narrow_joint_step_ratio`)로 추가 제한됩니다.

$$
\Delta_j = \min\Big(\rho\,\big(q^{\text{cmd,hi}}_j - q^{\text{cmd,lo}}_j\big),\; v_{\max}\Big), \qquad v_{\max} = \texttt{command\_speed\_limit}
$$

$$
\tilde q_j = q^{\text{start}}_j + u_j\,\Delta_j, \qquad u_j \sim \mathcal{U}(-1, 1)
$$

경계를 넘은 양은 안쪽으로 반사합니다. $\Delta_j \le \tfrac12(\text{범위})$이므로 한 번의 반사로 충분합니다.

$$
\tilde q_j \leftarrow
\begin{cases}
2\,q^{\text{cmd,hi}}_j - \tilde q_j, & \tilde q_j > q^{\text{cmd,hi}}_j \\
2\,q^{\text{cmd,lo}}_j - \tilde q_j, & \tilde q_j < q^{\text{cmd,lo}}_j \\
\tilde q_j, & \text{otherwise}
\end{cases}
\qquad\Longrightarrow\qquad q^{\text{start}} \leftarrow \tilde q
$$

#### 1.3 유지 시간 (`commands.py:87-101`)

명령마다 유지 시간을 뽑고, 매 policy step $\Delta t$씩 줄여 0 이하가 되면 재샘플합니다.

$$
\tau \sim \mathcal{U}(T_{\min}, T_{\max}), \qquad \tau \leftarrow \tau - \Delta t, \qquad \tau \le 0 \Rightarrow \text{resample}
$$

reset 때는 $q^{\text{start}} = q^{d}$로 되돌리고 $\tau$를 새로 뽑습니다. 즉 episode의 첫 명령은 default 자세입니다.

#### 1.4 FK와 명령 벡터 (`commands.py:116-120`, `81-85`)

pytorch_kinematics chain(root = pelvis)으로 동차 변환을 구합니다.

$$
{}^{B}T_i(q) = \begin{bmatrix} {}^{B}R_i(q) & {}^{B}p_i(q) \\ 0 & 1 \end{bmatrix}, \qquad
{}^{B}\mathbf{q}_i = \operatorname{unique}\big(\operatorname{quat}({}^{B}R_i)\big), \qquad \operatorname{unique}(\mathbf{q}) = \operatorname{sign}(w)\,\mathbf{q}
$$

명령은 $q^{\text{start}}$의 FK입니다. 팔꿈치는 위치만 씁니다.

$$
(p^{*}_i, \mathbf{q}^{*}_i) = \text{FK}_i(q^{\text{start}}), \qquad
c = \Big[\, {}^{B}p^{*}_{1:2},\ {}^{B}\mathbf{q}^{*}_{1:2},\ {}^{B}p^{*}_{3:4},\ {}^{B}p^{*}_{5:6},\ {}^{B}\mathbf{q}^{*}_{5:6} \,\Big] \in \mathbb{R}^{6+8+6+6+8 = 34}
$$

---

### 2. 행동 → 관절 토크

#### 2.1 관절별 action scale (`G1_spinal_env.py:48-49`, `155-158`)

$$
s_j = \lambda \cdot \max\big(q^{d}_j - q^{\text{lo}}_j,\; q^{\text{hi}}_j - q^{d}_j\big), \qquad \lambda = \texttt{action\_scale\_factor} = 1
$$

$|a_j| = 1$이면 관절 $j$의 넓은 쪽 soft limit에 닿습니다. action은 clip하지 않습니다(squash도 없음).

#### 2.2 PD 목표 (`G1_spinal_env.py:169-171`)

$$
q^{\text{tgt}} = \operatorname{clip}\big(q^{d} + s \odot a,\; q^{\text{lo}},\; q^{\text{hi}}\big)
$$

#### 2.3 Implicit PD 액추에이터 (G1_23dof asset)

PhysX가 매 substep에서 아래 토크를 적용합니다.

$$
\tau_j = \operatorname{sat}_{\pm\tau^{\max}_j}\Big( K_j\,(q^{\text{tgt}}_j - q_j) - D_j\,\dot q_j \Big), \qquad
K_j = J_j\,\omega^2, \qquad D_j = 2\,\zeta\,J_j\,\omega
$$

여기서 $J_j$는 armature, $\omega = 2\pi \cdot 10$ rad/s, $\zeta = 2$입니다. 예: hip은 $J = 0.025$이므로 $K = 99.1$, $D = 6.31$입니다.

#### 2.4 초기 정책 노이즈 (`ppo_cfg.yaml`, `train.py`)

$$
a_t \sim \mathcal{N}\big(\mu_\theta(O_t),\ \sigma^2 I\big), \qquad \sigma_0 = e^{-1.2} \approx 0.30
$$

관절 목표 노이즈의 크기는 대략 $\sigma\, s_j$입니다(넓은 관절 약 0.8 rad, ankle_roll 약 0.07 rad). `action_rate` 항의 기댓값은 다음과 같습니다.

$$
\mathbb{E}\Big[\sum_j (a_{t,j} - a_{t-1,j})^2\Big] \approx 23 \cdot 2\sigma^2 \approx 4.1 \qquad (\sigma = 1 \text{ 이면 } 46)
$$

---

### 3. 매달기 (jig)

#### 3.1 force 모드 (기본, `G1_spinal_env.py:175-198`)

torso에 스프링-댐퍼 점 두 개 $k \in \{1,2\}$를 둡니다. 위치는 torso frame에서 어깨 높이 ${}^{T}r_k = (0, \pm 0.10, 0.25)$ m입니다.

점 위치, CoM 기준 lever, 점 속도:

$$
p_k = p_T + R_T\,{}^{T}r_k, \qquad
\ell_k = p_k - c_T, \qquad
v_k = v_{c_T} + \omega_T \times \ell_k
$$

여기서 $p_T, R_T$는 torso link pose, $c_T$는 torso CoM, $v_{c_T}, \omega_T$는 CoM 선속도와 각속도입니다(모두 world frame).

점 목표는 reset 때 한 번 정하고 episode 동안 world에 고정합니다(`G1_spinal_env.py:344-347`).

$$
p^{*}_k = p_B(0) + R_B(0)\big({}^{B}d_T + {}^{T}r_k\big)
$$

${}^{B}d_T = (-0.0040,\ 0,\ 0.044)$ m는 default 자세(waist 0)에서 pelvis → torso 위치이고, FK로 구합니다(`G1_spinal_env.py:55-56`). $p_B(0), R_B(0)$는 reset 직후 root pose(높이 1.5 m, yaw 랜덤)입니다.

점마다의 힘은 축마다 한 줄씩 작성되어 있습니다. 한 줄을 주석 처리하면 그 축이 자유가 됩니다.

$$
f_{k,x} = K_p\, e_{k,x} - K_d\, v_{k,x}, \qquad
f_{k,y} = K_p\, e_{k,y} - K_d\, v_{k,y}, \qquad
f_{k,z} = K_p\, e_{k,z} - K_d\, v_{k,z} + \tfrac12 M g
$$

$$
e_k = p^{*}_k - p_k, \qquad K_p = 5000\ \text{N/m}, \qquad K_d = 570\ \text{N s/m}, \qquad M = \sum_b m_b \approx 32.1\ \text{kg}
$$

$z$ 줄의 $\tfrac12 Mg$는 체중 feed-forward입니다. 두 점이 합쳐 전체 체중을 들기 때문에 정적 처짐이 0입니다. $K_d$는 질량 절반에 대한 임계 감쇠 근처입니다.

$$
K_d^{\text{crit}} = 2\sqrt{K_p \cdot \tfrac{M}{2}} = 2\sqrt{5000 \cdot 16.05} \approx 567, \qquad
\omega_{\text{jig}} = \sqrt{\frac{K_p}{M/2}} \approx 17.6\ \text{rad/s}\ (2.8\ \text{Hz})
$$

torso CoM에 걸리는 합력과 합토크(world frame):

$$
F = \sum_{k=1}^{2} f_k, \qquad \tau_{\text{jig}} = \sum_{k=1}^{2} \ell_k \times f_k
$$

- 적용 경로는 `instantaneous_wrench_composer.add_forces_and_torques(..., is_global=True)`입니다. 매 substep 초기화되므로 그때의 최신 link pose로 변환됩니다.
- 토크는 직접 계산해 넘깁니다. Isaac Lab의 `positions` 경로는 global 위치를 link frame으로 회전하지 않는 문제가 있어서 쓰지 않습니다.

진단값(`Diagnostics / Jig_Error_m`):

$$
\varepsilon_{\text{jig}} = \frac12 \sum_{k=1}^{2} \lVert e_k \rVert
$$

#### 3.2 ball 모드 (`G1_spinal_env.py:133-145`, `199-202`)

kinematic(충돌 없는) anchor $a$와 torso 사이에 `UsdPhysics.SphericalJoint`를 둡니다. joint는 위치만 구속하고 회전은 자유입니다.

$$
p_T + R_T\,{}^{T}r_b = a, \qquad {}^{T}r_b = (0.0039635,\ 0,\ 0.45)\ \text{m}
$$

$x = 0.0039635$는 ${}^{B}d_T$의 $x$ 성분을 상쇄합니다. 그래서 waist가 0이면 pivot은 pelvis 원점 바로 위에 옵니다.

$$
p_B + R_B\big({}^{B}d_T + {}^{T}r_b\big) = p_B + R_B\,(0,\ 0,\ 0.494) = p_B + (0,\ 0,\ 0.494) \qquad (R_B \text{는 yaw만})
$$

따라서 anchor를 $(0,\ 0,\ h + 0.044 + 0.45)$에 두면, yaw를 랜덤화해도 reset 직후 joint 위반이 없습니다. 진단값은 다음과 같습니다.

$$
\varepsilon_{\text{jig}} = \big\lVert p_T + R_T\,{}^{T}r_b - a \big\rVert
$$

#### 3.3 중력 curriculum (주석 처리됨, `G1_spinal_env.py:160-164`)

켜면 전역 중력을 진행도에 따라 키웁니다. feed-forward $\tfrac12 Mg$도 같은 $g$를 쓰도록 `sim.cfg.gravity`를 함께 바꿉니다.

$$
g(t) = \kappa(t)\, g_0, \qquad \kappa: 0 \to 1
$$

---

### 4. 측정과 오차 (`_compute_intermediate_values`, `G1_spinal_env.py:355-381`)

#### 4.1 limb pose = 측정 관절각의 FK (`:367`)

$$
\big({}^{B}p_i,\ {}^{B}\mathbf{q}_i\big) = \text{FK}_i(q)
$$

- articulation은 강체이므로 이 값은 시뮬레이터 링크 pose와 같습니다(4.4의 검증).
- reset 직후에는 시뮬레이터 링크 버퍼가 다음 physics step까지 이전 episode 값입니다. 반면 $q$는 쓰기 즉시 갱신됩니다. FK를 쓰면 reset 직후에도 올바른 값이 나옵니다.

#### 4.2 추종 오차 (`:370-372`)

$$
e^{\text{pos}}_i = \big\lVert {}^{B}p^{*}_i - {}^{B}p_i \big\rVert, \qquad i = 1, \dots, 6
$$

$$
e^{\text{rot}}_i = \big\lVert \operatorname{Log}\big(\mathbf{q}^{*}_i \otimes \mathbf{q}_i^{-1}\big) \big\rVert \in [0, \pi], \qquad i \in \mathcal{R}
$$

$\operatorname{Log}$은 쿼터니언을 회전 벡터로 바꾸는 사상입니다(`quat_error_magnitude`).

#### 4.3 self-collision event (`:375-376`)

바닥이 없고 env 간 충돌은 꺼져 있으므로, 접촉은 모두 자기 충돌입니다. contact sensor history $H = 3$ substep 안에서 어느 링크든 1 N을 넘으면 event입니다.

$$
\mathbb{1}_{\text{sc}} = \mathbb{1}\Big[\max_{h \le H,\ b}\ \lVert F^{\text{net}}_{h,b} \rVert > 1\ \text{N}\Big]
$$

#### 4.4 FK 검증 (한 번, 첫 physics step 후, `G1_spinal_env.py:312-322`)

시뮬레이터 링크 pose를 pelvis frame으로 옮깁니다.

$$
{}^{B}p^{\text{sim}}_i = R_B^{\top}\big({}^{W}p^{\text{sim}}_i - p_B\big), \qquad
{}^{B}\mathbf{q}^{\text{sim}}_i = \mathbf{q}_B^{-1} \otimes {}^{W}\mathbf{q}^{\text{sim}}_i
$$

모든 env와 링크에서 아래를 만족해야 합니다. 하나라도 넘으면 `RuntimeError`입니다.

$$
\max_{n,i} \big\lVert {}^{B}p_i - {}^{B}p^{\text{sim}}_i \big\rVert \le 10^{-3}\ \text{m}, \qquad
\max_{n,i} \big\lVert \operatorname{Log}\big({}^{B}\mathbf{q}_i \otimes ({}^{B}\mathbf{q}^{\text{sim}}_i)^{-1}\big) \big\rVert \le 10^{-2}\ \text{rad}
$$

URDF(FK)와 USD(시뮬레이터)의 불일치를 학습 시작 시점에 잡습니다.

#### 4.5 정규화용 초과량 (`:379-381`)

$$
\text{lim}_j = \max(q^{\text{lo}}_j - q_j,\ 0) + \max(q_j - q^{\text{hi}}_j,\ 0), \qquad
\text{tlim}_j = \max\big(|\tau_j| - 0.8\,\tau^{\max}_j,\ 0\big)
$$

---

### 5. 관측과 critic 상태

#### 5.1 actor 관측 (`G1_spinal_env.py:205-218`)

$$
o_t = \Big[\, c,\ \ {}^{B}g,\ \ {}^{B}\omega_B,\ \ q - q^{d},\ \ \dot q,\ \ a_{t-1} \,\Big] \in \mathbb{R}^{34 + 3 + 3 + 23 + 23 + 23 = 109}
$$

${}^{B}g = R_B^{\top}(0,0,-1)$는 projected gravity, ${}^{B}\omega_B$는 pelvis 각속도(body frame)입니다.

#### 5.2 critic 상태 (`G1_spinal_env.py:221-233`, asymmetric actor-critic)

$$
s_t = \Big[\, o_t,\ \ q^{\text{start}} - q^{d},\ \ q^{\text{start}} - q,\ \ {}^{B}p_{1:6},\ \ {}^{B}\mathbf{q}_{\mathcal{R}},\ \ e^{\text{pos}}_{1:6},\ \ e^{\text{rot}}_{\mathcal{R}} \,\Big] \in \mathbb{R}^{109 + 23 + 23 + 18 + 16 + 6 + 4 = 199}
$$

#### 5.3 history (`CircularBuffer`, 길이 $L = 5$)

$$
O_t = \big[o_{t-4},\ \dots,\ o_t\big] \in \mathbb{R}^{545}, \qquad S_t = \big[s_{t-4},\ \dots,\ s_t\big] \in \mathbb{R}^{995}
$$

reset 후 첫 append는 history 5칸을 모두 그 값으로 채웁니다($o_{t-4} = \dots = o_t$).

---

### 6. 보상 (`_get_rewards`, `G1_spinal_env.py:236-305`)

#### 6.1 추종 보상 (좌우 평균)

$$
r^{\text{hand,pos}} = \frac12 \sum_{i=1}^{2} \exp\Big(-\frac{(e^{\text{pos}}_i)^2}{0.1^2}\Big), \qquad
r^{\text{elbow,pos}} = \frac12 \sum_{i=3}^{4} \exp\Big(-\frac{(e^{\text{pos}}_i)^2}{0.1^2}\Big), \qquad
r^{\text{foot,pos}} = \frac12 \sum_{i=5}^{6} \exp\Big(-\frac{(e^{\text{pos}}_i)^2}{0.1^2}\Big)
$$

$$
r^{\text{hand,rot}} = \frac12 \sum_{i=1}^{2} \exp\Big(-\frac{(e^{\text{rot}}_i)^2}{0.5^2}\Big), \qquad
r^{\text{foot,rot}} = \frac12 \sum_{i=5}^{6} \exp\Big(-\frac{(e^{\text{rot}}_i)^2}{0.5^2}\Big)
$$

길이 척도는 위치 0.1 m, 자세 0.5 rad입니다. 오차가 척도와 같으면 보상은 $e^{-1} \approx 0.37$입니다.

#### 6.2 페널티 (선형)

$$
P^{\text{sc}} = -\mathbb{1}_{\text{sc}}, \qquad
P^{\text{lim}} = -\sum_j \text{lim}_j, \qquad
P^{\tau\text{lim}} = -\sum_j \text{tlim}_j
$$

$$
P^{\tau} = -\sum_j \tau_j^2, \qquad
P^{\dot q} = -\sum_j \dot q_j^2, \qquad
P^{\Delta a} = -\sum_j (a_{t,j} - a_{t-1,j})^2
$$

#### 6.3 합산

$$
r_t = \sum_{k \in \text{track}} w_k\, r^{k} + w_{\text{sc}} P^{\text{sc}} + w_{\text{lim}} P^{\text{lim}} + w_{\tau\text{lim}} P^{\tau\text{lim}} + w_{\tau} P^{\tau} + w_{\dot q} P^{\dot q} + w_{\Delta a} P^{\Delta a}
$$

| 가중치 | 값 |
|---|---|
| $w_{\text{hand,pos}}, w_{\text{hand,rot}}, w_{\text{elbow,pos}}, w_{\text{foot,pos}}, w_{\text{foot,rot}}$ | 1.0 |
| $w_{\text{sc}}$ | 1.0 |
| $w_{\text{lim}}$ | 10 |
| $w_{\tau\text{lim}}$ | $10^{-5}$ |
| $w_{\tau}$ | $10^{-7}$ |
| $w_{\dot q}$ | $10^{-4}$ |
| $w_{\Delta a}$ | 0.1 |

추종 보상의 최대 합은 5입니다. $a_{t-1}$은 scale 전 raw action입니다.

---

### 7. 종료와 reset

#### 7.1 종료 (`G1_spinal_env.py:325-327`)

실패 종료는 없고 time-out만 있습니다.

$$
\text{died} = 0, \qquad \text{time\_out} = \mathbb{1}\big[n_{\text{step}} \ge T_{\text{ep}}/\Delta t - 1\big]
$$

#### 7.2 reset (`G1_spinal_env.py:330-352`)

1. `robot.reset`과 base event를 실행합니다. root는 $(0, 0, 1.5)$ m에서 yaw $\psi \sim \mathcal{U}(-\pi, \pi)$로 시작하고, 관절은 $q = q^{d}$, $\dot q = 0$입니다.
2. history를 비우고 $a_{t-1} = 0$으로 둡니다.
3. jig 목표 $p^{*}_k$를 다시 계산합니다(3.1).
4. 명령을 $q^{\text{start}} = q^{d}$로 되돌립니다(1.3).
5. 중간값을 다시 계산합니다. limb pose는 FK이므로 이 시점에도 정확합니다(4.1).

---

### 8. Curriculum (`G1_spinal_env_cfg.py:87-101`)

진행도는 학습 timestep 기준입니다.

$$
t = \frac{N_{\text{step}}}{N_{\text{total}}} \in [0, 1], \qquad N_{\text{total}} = \texttt{train.timesteps}
$$

값은 시작값과 끝값 사이를 보간합니다(tuple은 원소별로 보간).

$$
x(t) = x_0 + \kappa(t)\,(x_1 - x_0)
$$

$$
\kappa_{\text{linear}}(t) = t, \qquad
\kappa_{\text{step}}(t) = \frac{1}{9}\,\#\big\{ m : \theta_m \le t \big\}, \qquad \theta_m \in \{0.1, 0.2, \dots, 0.9\}
$$

| 항목 | $x_0 \to x_1$ | schedule |
|---|---|---|
| `resampling_time_range` $(T_{\min}, T_{\max})$ | $(3, 4) \to (0.5, 1)$ s | linear |
| `command_speed_limit` $v_{\max}$ | $0.05 \to 0.5$ rad | step (10단계, 0.05 rad씩) |

- entry를 주석 처리하면 commands cfg의 고정값을 씁니다: $(T_{\min}, T_{\max}) = (2, 3)$ s, $v_{\max} = 0.3$ rad.
- play cfg는 curriculum을 끄고 최종값 $(0.5, 1)$ s, $0.5$ rad를 씁니다.

---

## Code

이 문서의 수식에 대응하는 코드 위치입니다(모두 적용됨).

| 메커니즘 | 위치 |
|---|---|
| 명령 범위, random walk, 반사, 유지 시간 | `commands.py:67-68`, `87-114` |
| FK와 명령 벡터 | `commands.py:81-85`, `116-120` |
| action scale, PD 목표 | `G1_spinal_env.py:48-49`, `155-158`, `169-171` |
| force jig | `G1_spinal_env.py:175-198`, 목표 `344-347`, torso offset `55-56` |
| ball jig | `G1_spinal_env.py:133-145`, `199-202`, anchor 높이 `G1_spinal_env_cfg.py:135` |
| 측정·오차·self-collision·정규화 | `G1_spinal_env.py:355-381` |
| FK 검증 | `G1_spinal_env.py:312-322` |
| 관측 / critic 상태 | `G1_spinal_env.py:205-233` |
| 보상 | `G1_spinal_env.py:236-305` |
| 종료 / reset | `G1_spinal_env.py:308-352` |
| curriculum | `G1_spinal_env_cfg.py:87-101` |
| 초기 std | `cfg/ppo_cfg.yaml`의 `models.policy.initial_log_std`, `src/spinal/main/train.py` 모델 생성 직후 |

---

## 스모크 테스트 결과 (2026-12-30, 64 envs, 48 steps)

| 항목 | force | ball |
|---|---|---|
| import / 등록 / 학습 루프 / checkpoint 재로딩 검증 | 통과 | 통과 |
| FK 검증 | 통과 | 통과 |
| actor 입력 / 출력(ONNX) | 545 / 23 | 545 / 23 |
| NaN | 없음 | 없음 |
| $\varepsilon_{\text{jig}}$ | 3 mm → 최대 27 mm | 0.1–0.2 mm (모든 env에 joint 복제 확인) |
| self-collision 비율 | 0 → 약 10–47% | 0 → 약 59% (마지막 step) |

- 48 step 안에 curriculum이 최종값까지 가므로 추종 오차가 커지는 것은 정상입니다.
- 첫 update 이후 $P^{\Delta a} \approx -6$으로, $\sigma_0 \approx 0.3$의 예상치(약 −4)와 맞습니다.
- 첫 rollout(1–24 step)에서 $P^{\Delta a}$가 약 −130까지 커집니다. AISL-RL actor의 관측 정규화가 PPO update 때만 갱신되어, 첫 rollout에서는 정규화되지 않은 관측이 들어가기 때문입니다. 프레임워크 동작이므로 이번 범위 밖입니다.
- FK 비용: 4096 env 기준 1회 약 2 ms.

이전 v5 계획 문서(코드 전문 포함)는 `/tmp/claude-1000/s/450111900776/scratchpad/solution_v5_applied.md`에 백업했습니다.
