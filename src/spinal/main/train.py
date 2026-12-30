"""
Script to train a RL agent.
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import gymnasium as gym
import os
import time
import torch
import onnxruntime as ort
import copy
import numpy as np
import collections
import json
import math
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Play a checkpoint of an RL agent.")
parser.add_argument("--seed", type=int, default=None, help="Seed of RL environment")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=500, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--disable_fabric", type=bool, default=False, help="Disable fabric and use USD I/O operations.")
parser.add_argument("--num_envs", type=int, default=4096, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default="G1-spinal", help="Name of the task.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint.")
parser.add_argument("--arl-weights", type=str, default=None)
parser.add_argument("--output-dir", type=str, default=None)
parser.add_argument("--train-steps", type=int, default=None)

parser.add_argument("--algorithm",
                    type=str,
                    default="PPO",
                    choices=["PPO", "SAC", "TD3", "MAPPO"],
                    help="The RL algorithm used for training the agent.")

parser.add_argument("--model",
                    type=str,
                    default="MLP",
                    choices=["MLP", "Shared"],
                    help="The NN model used for training the agent.")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# launch omniverse app
args_cli.headless = True                    # Headless mode
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import lib
import spinal.envs

from wrapper.isaaclab_wrapper import IsaacLabWrapper
from wrapper.record_wrapper import RecordVideo
from lib.utils.parse_utils import parse_env_cfg, load_cfg_from_registry
from lib.buffer.rolloutbuffer import RolloutBuffer
from lib.model.model_factory import ModelFactory
from isaaclab.envs.common import ViewerCfg
from nominal_policy.arl.metrics import train_metric_values
from nominal_policy.arl.progress import publish_progress, stop_requested

# config shortcuts
algorithm = args_cli.algorithm.lower()
model = args_cli.model.lower() if args_cli.model is not None else None

def main():
    """
    Train the configured policy and optionally collect reproducible ARL evidence.
    """

    # ============================= Config Parsing ===============================
    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric)
    try:
        cfg = load_cfg_from_registry(args_cli.task, f"rl_{algorithm}_cfg_entry_point")
    except ValueError as e:
        if args_cli.arl_weights is not None:
            raise
        print(e)
        return

    if args_cli.arl_weights is not None:
        if args_cli.task != "G1-gait" or algorithm != "mappo" or model != "shared":
            raise ValueError("ARL currently supports G1-gait MAPPO Shared.")
        weights = json.loads(Path(args_cli.arl_weights).read_text())
        if not isinstance(weights, dict):
            raise ValueError("Reward weights must be a JSON object.")
        # Tune active reward parameters without changing reset or termination rules.
        reward_parameters = {name for name in dir(env_cfg) if name.startswith("w_")}
        reward_parameters.update({"single_contact_window", "air_time_threshold", "z_c",
                                  "arm_pose_stand_scale", "ang_momentum_scale"})
        for key, value in weights.items():
            if key not in reward_parameters or not hasattr(env_cfg, key):
                raise ValueError(f"Unknown reward parameter: {key}")
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid reward parameter: {key}")
            if key in {"single_contact_window", "z_c", "arm_pose_stand_scale", "ang_momentum_scale"} and value <= 0:
                raise ValueError(f"Reward parameter must be positive: {key}")
            setattr(env_cfg, key, float(value))
        env_cfg.collect_arl_metrics = True
    if args_cli.train_steps is not None:
        steps = args_cli.train_steps
        if steps <= 0 or steps % cfg["agent"]["rollouts"]:
            raise ValueError("Train steps must be a positive multiple of rollouts.")
        cfg["train"]["timesteps"] = steps

    # specify directory for logging experiments (load checkpoint)
    log_root_path = os.path.join("logs", cfg["agent"]["experiment"]["directory"])
    log_root_path = os.path.abspath(log_root_path)
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_{algorithm}"
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    print(f"[INFO] Exact experiment name requested from command line: {log_dir}")
    if cfg["agent"]["experiment"]["experiment_name"]:
        log_dir += f"_{cfg['agent']['experiment']['experiment_name']}"
    log_dir = os.path.join(log_root_path, log_dir)
    if args_cli.output_dir is not None:
        log_dir = os.path.abspath(args_cli.output_dir)
        Path(log_dir).mkdir(parents=True, exist_ok=True)
    if args_cli.arl_weights is not None:
        # Preserve reward thresholds and arm-specific coefficients in every snapshot.
        actual_weights = {name: getattr(env_cfg, name) for name in sorted(reward_parameters)}
        Path(log_dir, "weights.json").write_text(json.dumps(actual_weights, indent=2))
        publish_progress(log_dir, "initializing", step=0, total_steps=cfg["train"]["timesteps"])
        if args_cli.video:
            env_cfg.viewer = ViewerCfg(origin_type="asset_root", asset_name="robot",
                                       env_index=0, eye=(0.0, 3.0, 0.5),
                                       lookat=(0.0, 0.0, 0.0))

    # ============================ Env & Wrapper Spawn ================================

    # Create isaac environment
    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed
        cfg["agent"]["seed"] = args_cli.seed
    else:
        env_cfg.seed = cfg.get("seed", None)
        cfg["agent"]["seed"] = cfg.get("seed", 42) # 42 is a default seed (equal to env)
    env_cfg.total_timesteps = cfg["train"]["timesteps"]
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # wrap for video recording
    if args_cli.video:
        total = cfg["train"]["timesteps"]
        if args_cli.arl_weights is not None:
            length = min(args_cli.video_length, max(2, total // 5))
            starts = {0, total // 4, total // 2, 3 * total // 4, total - length}
            video_kwargs = {
                "video_folder": os.path.join(log_dir, "videos"),
                "step_trigger": lambda step: step in starts,
                "video_length": length - 1,
                "disable_logger": True,
            }
        else:
            args_cli.video_interval = max(1, total // 5)
            video_kwargs = {
                "video_folder": os.path.join(log_dir, "videos", "train"),
                "step_trigger": lambda step: step % args_cli.video_interval == 0,
                "video_length": args_cli.video_length,
                "disable_logger": True,
            }
        env = RecordVideo(env, **video_kwargs)

    # Get environment (step) dt for real-time evaluation
    try:
        dt = env.step_dt
    except AttributeError:
        dt = env.unwrapped.step_dt

    # Wrap around environment
    env = IsaacLabWrapper(env)  

    write_interval = cfg["agent"]["experiment"]["write_interval"]
    checkpoint_interval = cfg["agent"]["experiment"]["checkpoint_interval"]
    if write_interval == "auto":
        write_interval = max(1, cfg["train"]["timesteps"] // 100)
    if checkpoint_interval == "auto":
        checkpoint_interval = max(1, cfg["train"]["timesteps"] // 5)

    # ======================= Buffer =========================
    multi_agent = algorithm == "mappo"
    cfg["models"]["multi_agent"] = multi_agent
    # Initialization
    if cfg["buffer"]["buffer_size"] == -1:
        cfg["buffer"]["buffer_size"] = cfg["agent"]["rollouts"]
    else:
        raise RuntimeError("Replaybuffer for Off-policy algorithm is not implemented yet.")
    
    possible_agents = None
    if multi_agent:
        obs_size = {}
        state_size = {}
        act_size = {}
        buffers = {}
        possible_agents = env._unwrapped.cfg.possible_agents
        num_agent = len(possible_agents)
        for uid in possible_agents:
            observation_space = env.observation_space[uid]
            action_space = env.action_space[uid]
            if env.state_space:
                state_space = env.state_space[uid]
                cfg["agent"]["async_actor_critic"] = True
            else:
                state_space = None
                cfg["agent"]["async_actor_critic"] = False
            
            buffer = RolloutBuffer(cfg["buffer"]["buffer_size"], env.num_envs, device=env.device)
            buffer.init_buffer(observation_space, state_space, action_space)
            buffers[uid] = buffer
            obs_size[uid] = buffer.tensors["observations"].shape[-1]
            state_size[uid] = buffer.tensors["states"].shape[-1] if env.state_space else obs_size[uid]
            act_size[uid] = buffer.tensors["actions"].shape[-1]

    else:
        observation_space = env.observation_space
        action_space = env.action_space
        if env.state_space:
            state_space = env.state_space
            cfg["agent"]["async_actor_critic"] = True
        else:
            state_space = None
            cfg["agent"]["async_actor_critic"] = False
        
        buffer = RolloutBuffer(cfg["buffer"]["buffer_size"], env.num_envs, device=env.device)
        buffer.init_buffer(observation_space, state_space, action_space)
        obs_size = buffer.tensors["observations"].shape[-1]
        state_size = buffer.tensors["states"].shape[-1] if env.state_space else obs_size
        act_size = buffer.tensors["actions"].shape[-1]

    # ====================== Model Spawn  ==========================
    # Overwrite cfg by cli argument
    if model is not None:
        cfg["models"]["model_type"] = model
    
    model_manager = ModelFactory(cfg=cfg["models"], device=env.device)
    if model_manager.model_class == "mlp":
        models = model_manager.generate_mlp_models(observation_size=obs_size,
                                                   state_size=state_size,
                                                   action_size=act_size,
                                                   possible_agents=possible_agents)
    else:
        raise RuntimeError("Not supported class")

    # Optional initial exploration std for the single-agent actor; a loaded checkpoint overrides it
    initial_log_std = cfg["models"]["policy"].get("initial_log_std")
    if initial_log_std is not None and not multi_agent:
        models["actor"].log_std_parameter.data.fill_(initial_log_std)

    # ====================== Agent Spawn  ==========================
    if multi_agent:
        if model_manager.model_type == "mlp":
            from lib.agent.mappo import MAPPO
            agent = MAPPO(observation_space=env.observation_space,
                          state_space=env.state_space,
                          action_space=env.action_space,
                          possible_agents=possible_agents,
                          model=models,
                          buffer=buffers,
                          device=env.device,
                          cfg=cfg["agent"])
        
        elif model_manager.model_type == "shared":
            from lib.agent.cooperative_mappo import CooperativeMAPPO
            agent = CooperativeMAPPO(observation_space=env.observation_space,
                                    state_space=env.state_space,
                                    action_space=env.action_space,
                                    possible_agents=possible_agents,
                                    model=models,
                                    buffer=buffers,
                                    device=env.device,
                                    cfg=cfg["agent"])
        
        else:
            raise RuntimeError("Unvalid model type.")

    else:
        from lib.agent.ppo import PPO
        agent = PPO(model=models,
                    buffer=buffer, 
                    device=env.device,
                    cfg=cfg["agent"])
    
    # Checkpoint
    if args_cli.checkpoint is not None:
        resume_path = os.path.abspath(args_cli.checkpoint)
        agent.load(resume_path)
        print(f"[INFO] Get checkpoint from {resume_path}")
    else:
        print("[INFO] Unfortunately a pre-trained checkpoint is not found for this task.")
        resume_path = None
    
    # Verify save logic
    verify_save_logic = True
    if verify_save_logic:
        test_agent = copy.deepcopy(agent)

    # ======================= Training ============================

    # Tensorboard Wrtier
    writer = SummaryWriter(log_dir=log_dir)
    cumulative_rewards = None
    cumulative_timesteps = None
    tracking_data = collections.defaultdict(list)
    track_rewards = collections.deque(maxlen=env.num_envs)
    track_timesteps = collections.deque(maxlen=env.num_envs)
    CLI_track_rewards = collections.deque(maxlen=env.num_envs)
    CLI_track_timesteps = collections.deque(maxlen=env.num_envs)
    CLI_step_reward_means = collections.deque(maxlen=env.num_envs)
    t1_rollout = time.time()
    t2_rollout = 0
    t1_update = 0
    t2_update = 0

    arl = args_cli.arl_weights is not None
    target = cfg["train"]["timesteps"]
    started = time.monotonic()
    timestep = 0
    try:
        # Reset environment
        obs, states, infos = env.reset()
        timestep = 0
        rollout = 0
        elapsed_time = 0
    
        # Record actual simulator progress from the first rollout.
        if arl:
            publish_progress(log_dir, "training", step=0, total_steps=target)

        # Simulate environment
        while simulation_app.is_running() and (timestep < target if arl else timestep <= target):

            # ================== Interaction Phase =====================
            with torch.no_grad():
                # agent stepping
                actions, action_log_probs, _ = agent.act(obs, infos, timestep=timestep, deterministic=False)
                # env stepping
                next_obs, next_states, rewards, terminated, truncated, next_infos = env.step(actions)
                # update rollout number
                timestep += 1
        
                # Insert data to the buffer
                agent.insert_data(observations=obs,
                                  states=states,
                                  actions=actions,
                                  action_log_probs=action_log_probs.reshape(-1, 1),
                                  rewards=rewards,
                                  next_observations=next_obs,
                                  next_states=next_states,
                                  truncated=truncated,
                                  terminated=terminated,
                                  infos=infos)
        
            # Parameter update
            if timestep % buffer.buffer_size == 0:
                if buffer.memory_index == 0:
                    t2_rollout = time.time()

                    t1_update = time.time()
                    policy_loss, value_loss, entropy_loss, approx_kl, learning_rate = agent.update()
                    if arl:
                        if not all(math.isfinite(float(value)) for value in
                                   (policy_loss, value_loss, entropy_loss, approx_kl)):
                            raise FloatingPointError("Non-finite optimization metric.")
                    if args_cli.arl_weights is not None:
                        actor_lr = agent.optimizers["actor"]["shared"].param_groups[0]["lr"]
                        for name, value in {
                            "policy_loss": policy_loss, "value_loss": value_loss,
                            "entropy_loss": entropy_loss, "approx_kl": approx_kl,
                            "learning_rate": actor_lr,
                        }.items():
                            writer.add_scalar(f"Optimization / {name}", value, timestep)
                    t2_update = time.time()

                    rollout += 1
                else:
                    raise RuntimeError("Discrepency appears between Buffer Logic and Rollout Policy.")
            
            # =============== Logging Phase ================

            # Data setting for logging
            if multi_agent:
                logged_reward = rewards.view(-1, num_agent)
                logged_reward = torch.mean(logged_reward, dim=-1).unsqueeze(-1) # Mean value of agent axis
            else:
                logged_reward = rewards

            if cumulative_rewards is None:
                cumulative_rewards = torch.zeros_like(logged_reward, dtype=torch.float32)
                cumulative_timesteps = torch.zeros_like(logged_reward, dtype=torch.int32)
        
            # Accumulates per-step rewards
            cumulative_rewards.add_(logged_reward)
            cumulative_timesteps.add_(1)
            # Mean of per-step rewards (Mean value of env axis)
            CLI_step_reward_means.append(torch.mean(logged_reward, dim=0).item())

            done = (terminated | truncated).squeeze(-1)
            finished_episodes = done.nonzero(as_tuple=False).squeeze(-1)
            if finished_episodes.numel():
                # Storage cumulative rewards and timesteps
                track_rewards.extend(cumulative_rewards[finished_episodes][:, 0].reshape(-1).tolist())
                track_timesteps.extend(cumulative_timesteps[finished_episodes][:, 0].reshape(-1).tolist())
                CLI_track_rewards.extend(cumulative_rewards[finished_episodes][:, 0].detach().cpu().tolist())
                CLI_track_timesteps.extend(cumulative_timesteps[finished_episodes][:, 0].detach().cpu().tolist())
                # reset the cumulative rewards and timesteps
                cumulative_rewards[finished_episodes] = 0
                cumulative_timesteps[finished_episodes] = 0

            # record data
            tracking_data["Reward / Instantaneous reward (max)"].append(torch.max(logged_reward).item())
            tracking_data["Reward / Instantaneous reward (min)"].append(torch.min(logged_reward).item())
            tracking_data["Reward / Instantaneous reward (mean)"].append(torch.mean(logged_reward).item())

            task_reward = next_infos.get("reward", None)
            if task_reward is not None:
                for k, v in task_reward.items():
                    # Mean value of env axis
                    tracking_data[k].append(torch.mean(v.float()).item())

            if args_cli.arl_weights is not None:
                for key, value in train_metric_values(next_infos["arl_metrics"], task_reward,
                                                      env_cfg).items():
                    tracking_data[key].append(value)

            if len(track_rewards):
                track_reward_np = np.array(track_rewards)
                track_timestep_np = np.array(track_timesteps)

                tracking_data["Reward / Total reward (max)"].append(np.max(track_reward_np))
                tracking_data["Reward / Total reward (min)"].append(np.min(track_reward_np))
                tracking_data["Reward / Total reward (mean)"].append(np.mean(track_reward_np))

                tracking_data["Episode / Total timesteps (max)"].append(np.max(track_timestep_np))
                tracking_data["Episode / Total timesteps (min)"].append(np.min(track_timestep_np))
                tracking_data["Episode / Total timesteps (mean)"].append(np.mean(track_timestep_np))

                # reset data containers for next iteration
                track_rewards.clear()
                track_timesteps.clear()
        
            # Tensorboard logging
            if timestep % write_interval == 0 or (arl and timestep == target):
                for k, v in tracking_data.items():
                    if k.endswith("(min)"):
                        writer.add_scalar(k, np.min(v), timestep)
                    elif k.endswith("(max)"):
                        writer.add_scalar(k, np.max(v), timestep)
                    else:
                        writer.add_scalar(k, np.mean(v), timestep)
                # reset data containers for next iteration
                if args_cli.arl_weights is not None:
                    for raw, metric in {
                        "velocity_error_sq": "velocity_rmse_mps",
                        "yaw_rate_error_sq": "yaw_rate_rmse_rps",
                        "tilt_sq": "tilt_rms_rad",
                        "vertical_velocity_sq": "vertical_velocity_rms_mps",
                        "arm_action_rate_sq": "arm_action_rate_rms_per_s",
                        "leg_action_rate_sq": "leg_action_rate_rms_per_s",
                    }.items():
                        value = np.mean(tracking_data[f"Physical / {raw}"])
                        writer.add_scalar(f"Physical / {metric}", np.sqrt(value), timestep)
                    pairs = [("termination_fraction", "completion_fraction", "failure_rate")]
                    for side in ("left", "right"):
                        pairs.append((f"{side}_swing_sum_s", f"{side}_touchdown_fraction",
                                      f"{side}_swing_s"))
                    for num, den, metric in pairs:
                        denominator = np.sum(tracking_data[f"Physical / {den}"])
                        if denominator > 0:
                            numerator = np.sum(tracking_data[f"Physical / {num}"])
                            writer.add_scalar(f"Physical / {metric}", numerator / denominator, timestep)
                    writer.flush()
                tracking_data.clear()

            # CLI Logging about the training process at each parameter update
            if timestep % buffer.buffer_size == 0 and buffer.memory_index == 0:
                per_step_reward = float(np.mean(CLI_step_reward_means)) if len(CLI_step_reward_means) else float("nan")
                avg_ep_step = float(np.mean(CLI_track_timesteps)) if len(CLI_track_timesteps) else float("nan")
                avg_ep_reward = float(np.mean(CLI_track_rewards)) if len(CLI_track_rewards) else float("nan")

                ep_step = "-" if np.isnan(avg_ep_step) else f"{avg_ep_step:6.3f} steps"
                per_r = "-" if np.isnan(per_step_reward) else f"{per_step_reward:6.3f}"
                ep_r = "-" if np.isnan(avg_ep_reward) else f"{avg_ep_reward:6.3f}"

                elapsed_time += (t2_rollout + t2_update - t1_rollout - t1_update)
                e_h = int(elapsed_time // 3600)
                e_m = int((elapsed_time % 3600) // 60)
                e_s = int(elapsed_time % 60)
                total_rollout = int(cfg["train"]["timesteps"] // buffer.buffer_size)
                complete_time = (t2_rollout + t2_update - t1_rollout - t1_update) * (total_rollout - rollout)
                c_h = int(complete_time // 3600)
                c_m = int((complete_time % 3600) // 60)
                c_s = int(complete_time % 60)

                content_width = 64
                line_header = f"Step Progress {timestep} / {cfg['train']['timesteps']}"
                line_time_header = f"Time Progress  {e_h:02d}:{e_m:02d}:{e_s:02d}/{c_h:02d}:{c_m:02d}:{c_s:02d}"
                line_rollout_time = f"Rollout Time      : {t2_rollout - t1_rollout:6.3f} sec"
                line_train_time = f"Training Time     : {t2_update - t1_update:6.3f} sec"
                line_value_loss = f"Value Loss        : {value_loss:6.3f}"
                line_policy_loss = f"Policy Loss       : {policy_loss:6.3f}"
                line_entropy_loss = f"Entropy Loss      : {entropy_loss:6.3f}"
                line_approx_kl = f"Approximate KL    : {approx_kl:6.3f}"
                line_episode_step = f"Avg Episode Step  : {ep_step}"
                line_per_step_reward = f"Per-Step Rewards  : {per_r}"
                line_episode_reward = f"Epiode Rewards    : {ep_r}"

                print(f" ________________________________________________________________")
                print(f"|                                                                |")
                print(f"|{line_header.center(content_width)}|")
                print(f"|{line_time_header.center(content_width)}|")
                print(f"|________________________________________________________________|")
                print(f"|                                                                |")
                print(f"| {line_rollout_time:<{content_width-1}}|")
                print(f"| {line_train_time:<{content_width-1}}|")
                print(f"| {line_value_loss:<{content_width-1}}|")
                print(f"| {line_policy_loss:<{content_width-1}}|")
                print(f"| {line_entropy_loss:<{content_width-1}}|")
                print(f"| {line_approx_kl:<{content_width-1}}|")
                print(f"| {line_episode_step:<{content_width-1}}|")
                print(f"| {line_per_step_reward:<{content_width-1}}|")
                print(f"| {line_episode_reward:<{content_width-1}}|")
                print(f"|________________________________________________________________|")

                # update rollout time
                t1_rollout = time.time()
                if arl:
                    if not math.isfinite(per_step_reward):
                        raise FloatingPointError("Non-finite training reward.")
                    publish_progress(
                        log_dir, "training", step=timestep, total_steps=target,
                        rollout=rollout, elapsed_s=time.monotonic() - started,
                        eta_s=complete_time, reward=per_step_reward,
                        episode_steps=avg_ep_step if math.isfinite(avg_ep_step) else None,
                        policy_loss=float(policy_loss), value_loss=float(value_loss),
                        approx_kl=float(approx_kl),
                    )

            # Checkpoint save
            if timestep % checkpoint_interval == 0 or (arl and timestep == target):
                if arl:
                    publish_progress(log_dir, "saving_checkpoint",
                                     step=timestep, total_steps=target)
                checkpoint_path = os.path.join(log_dir, f"agent_{timestep}.pt")
                checkpoint_path_onnx = os.path.join(log_dir, f"agent_{timestep}.onnx") if not multi_agent else None
                agent.save(checkpoint_path, path_onnx=checkpoint_path_onnx)

                if verify_save_logic:
                    test_agent.load(checkpoint_path)
                    test_agent.set_running_mode("eval")
                    with torch.no_grad():
                        agent.set_running_mode("eval")
                        actions, _, _ = agent.act(obs, infos, timestep=timestep, deterministic=True)
                        test_actions, _, _ = test_agent.act(obs, infos, timestep=timestep, deterministic=True)
                        agent.set_running_mode("train")

                    if not torch.allclose(actions, test_actions):
                        max_err = (actions - test_actions).abs().max().item()
                        raise RuntimeError(f"Model mistmatch. Please check the save logic. [Max Error : {max_err}]")

                    if checkpoint_path_onnx is not None:
                        sess = ort.InferenceSession(checkpoint_path_onnx, providers=["CPUExecutionProvider"])
                        obs_np = obs.detach().cpu().numpy().astype(np.float32)
                        onnx_actions_np = sess.run(["actions"], {"observations": obs_np})[0]
                        onnx_actions = torch.from_numpy(onnx_actions_np).to(actions.device)
                        if not torch.allclose(actions, onnx_actions, atol=1e-5):
                            max_err = (actions - onnx_actions).abs().max().item()
                            raise RuntimeError(f"ONNX export mismatch. [Max Error : {max_err}]")

            # update
            obs = next_obs
            states = next_states
            infos = next_infos
            if arl and timestep % buffer.buffer_size == 0 and stop_requested():
                raise InterruptedError("ARL stop requested.")

    except (InterruptedError, KeyboardInterrupt):
        if arl:
            publish_progress(log_dir, "stopped", step=timestep, total_steps=target,
                             elapsed_s=time.monotonic() - started)
        raise
    except Exception as error:
        if arl:
            publish_progress(log_dir, "failed", step=timestep, total_steps=target,
                             error=repr(error), elapsed_s=time.monotonic() - started)
        raise
    finally:
        writer.flush()
        writer.close()
        env.close()

    # After the loop and its cleanup have completed.
    if arl:
        if timestep != target:
            raise RuntimeError("Training stopped before the requested timestep.")
        publish_progress(log_dir, "finished", step=timestep, total_steps=target,
                         elapsed_s=time.monotonic() - started)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
