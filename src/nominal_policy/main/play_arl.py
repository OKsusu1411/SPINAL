"""
Evaluate a G1-gait MAPPO Shared checkpoint for ARL.

Spawns four environments once, runs planned evaluation waves, scores only the first
episode of each environment per wave, and saves a 2x2 mosaic video plus metrics per wave.
"""

"""Launch Isaac Sim Simulator first."""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Evaluate G1-gait for ARL.")
parser.add_argument("--task", type=str, default="G1-gait", help="Name of the task.")
parser.add_argument("--checkpoint", type=str, required=True, help="Path to agent_<step>.pt.")
parser.add_argument("--output-dir", type=str, required=True, help="Play stage output directory.")
parser.add_argument("--seed", type=int, default=101, help="Base seed; wave i uses seed + i.")
parser.add_argument("--num_envs", type=int, default=4, choices=[4], help="Evaluation environments.")
parser.add_argument("--episodes", type=int, default=6, choices=range(4, 9),
                    help="Planned waves, i.e. scored episodes per environment.")
parser.add_argument("--render_passes", type=int, default=2,
                    help="Renders per mosaic view; >1 avoids stale annotator frames.")
parser.add_argument("--protocol", type=Path, help="ARL protocol defining recovery thresholds.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
# Always headless; cameras are required for rgb_array rendering.
args.headless = True
args.enable_cameras = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

"""Rest everything follows."""

import json
import math
import time

import torch

import lib
import nominal_policy.envs

from isaaclab.envs.common import ViewerCfg
from lib.utils.parse_utils import parse_env_cfg, load_cfg_from_registry
from lib.buffer.rolloutbuffer import RolloutBuffer
from lib.model.model_factory import ModelFactory
from lib.agent.cooperative_mappo import CooperativeMAPPO
from wrapper.isaaclab_wrapper import IsaacLabWrapper
from wrapper.record_wrapper import RecordVideo

from nominal_policy.arl.g1_gait import G1GaitARLEnv, DEFAULT_WAVES
from nominal_policy.arl.metrics import save_wave_results
from nominal_policy.arl.progress import publish_progress, stop_requested


def load_agent(env, cfg, path):
    """Construct the matching Shared MAPPO model and load a checkpoint for deterministic inference."""
    cfg["models"]["multi_agent"] = True
    cfg["models"]["model_type"] = "shared"
    cfg["agent"]["async_actor_critic"] = bool(env.state_space)
    # Inference only: no TensorBoard writes or checkpoints.
    cfg["agent"]["experiment"]["write_interval"] = 0
    cfg["agent"]["experiment"]["checkpoint_interval"] = 0
    if cfg["buffer"]["buffer_size"] != -1:
        raise RuntimeError("Replaybuffer for Off-policy algorithm is not implemented yet.")
    cfg["buffer"]["buffer_size"] = cfg["agent"]["rollouts"]

    agents = env._unwrapped.cfg.possible_agents
    buffers, obs_sizes, state_sizes, act_sizes = {}, {}, {}, {}
    for uid in agents:
        obs_space = env.observation_space[uid]
        state_space = env.state_space[uid] if env.state_space else None
        action_space = env.action_space[uid]
        buffer = RolloutBuffer(cfg["buffer"]["buffer_size"], env.num_envs, device=env.device)
        buffer.init_buffer(obs_space, state_space, action_space)
        buffers[uid] = buffer
        obs_sizes[uid] = buffer.tensors["observations"].shape[-1]
        state_sizes[uid] = buffer.tensors["states"].shape[-1] if state_space else obs_sizes[uid]
        act_sizes[uid] = buffer.tensors["actions"].shape[-1]
    factory = ModelFactory(cfg=cfg["models"], device=env.device)
    models = factory.generate_mlp_models(observation_size=obs_sizes, state_size=state_sizes,
                                         action_size=act_sizes, possible_agents=agents)
    agent = CooperativeMAPPO(observation_space=env.observation_space, state_space=env.state_space,
                             action_space=env.action_space, possible_agents=agents,
                             model=models, buffer=buffers, device=env.device, cfg=cfg["agent"])
    # Optimizer state is irrelevant for inference and may differ across checkpoint layouts.
    agent.load(str(Path(path).resolve()), load_optimizers=False)
    agent.set_running_mode("eval")
    return agent


def build_env_cfg(cfg):
    """Use the training env config, but remove random pushes/yaw and track one robot per view."""
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env_cfg.seed = args.seed
    cfg["agent"]["seed"] = args.seed
    env_cfg.total_timesteps = cfg["train"]["timesteps"]
    env_cfg.collect_arl_metrics = True
    # Separate evaluation robots so camera views do not include neighboring robots.
    env_cfg.scene.env_spacing = 20.0
    # Disturbances come only from the scheduled pushes.
    env_cfg.events.push_robot = None
    # Fixed initial yaw makes world-frame commands and pushes comparable across candidates.
    env_cfg.events.reset_base.params["pose_range"]["yaw"] = (0.0, 0.0)
    # Commands are overwritten every step; a long resampling time just avoids needless resamples.
    env_cfg.commands.resampling_time_range = (20.0, 20.0)
    env_cfg.plotter = None
    env_cfg.viz_data = None
    # Even tile size keeps the 2x2 mosaic H.264 friendly (960x540).
    env_cfg.viewer = ViewerCfg(origin_type="asset_root", asset_name="robot",
                               env_index=0, eye=(0.0, 3.0, 0.7), lookat=(0.0, 0.0, 0.0),
                               resolution=(480, 270))
    return env_cfg


def main():
    """Evaluate planned waves, flush recordings, and save per-wave evidence."""
    if args.task != "G1-gait":
        raise ValueError("No ARL evaluation adapter has been defined for this task.")
    if args.render_passes < 1:
        raise ValueError("--render_passes must be at least 1.")
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    waves = DEFAULT_WAVES[:args.episodes]
    protocol = json.loads(args.protocol.read_text()) if args.protocol else {}
    criteria = {"velocity_error_mps": 0.2, "tilt_rad": 0.2, "hold_s": 0.5,
                **protocol.get("recovery", {})}
    if any(not math.isfinite(criteria[key]) or criteria[key] <= 0
           for key in ("velocity_error_mps", "tilt_rad", "hold_s")):
        raise ValueError("Recovery thresholds and hold time must be positive and finite.")
    started = time.monotonic()
    publish_progress(output, "initializing", wave=0, total_waves=len(waves),
                     completed_episodes=0)

    cfg = load_cfg_from_registry(args.task, "rl_mappo_cfg_entry_point")
    env_cfg = build_env_cfg(cfg)
    raw_env = G1GaitARLEnv(cfg=env_cfg, render_mode="rgb_array")
    raw_env.arl_render_passes = args.render_passes
    dt = raw_env.step_dt
    horizon = raw_env.max_episode_length

    (output / "scenario_manifest.json").write_text(json.dumps({
        "task": args.task, "checkpoint": str(checkpoint), "seed": args.seed,
        "num_envs": args.num_envs, "episodes_per_env": args.episodes,
        "step_dt": dt, "max_episode_steps": horizon,
        "protocol_version": protocol.get("version"), "recovery_criteria": criteria,
        "command_frame": "world xy (m/s), initial yaw 0",
        "push_frame": "body-frame root velocity delta [vx, vy, vz, wx, wy, wz] applied before physics",
        "video_quadrants": {"top_left": 0, "top_right": 1, "bottom_left": 2, "bottom_right": 3},
        "waves": [{"wave_id": wave_id, "seed": args.seed + wave_id,
                   "scenarios": [{**case, "env_id": env_id,
                                  "push_steps": [round(t / dt) for t, _ in case["pushes"]],
                                  "command_steps": [round(c[0] / dt) for c in case["commands"]]}
                                 for env_id, case in enumerate(scenarios)]}
                  for wave_id, scenarios in enumerate(waves)],
    }, indent=2))

    agent = None
    try:
        for wave_id, scenarios in enumerate(waves):
            if stop_requested():
                raise InterruptedError("ARL stop requested.")
            raw_env.configure_wave(scenarios)
            # Fresh wrappers per wave: IsaacLabWrapper resets only once, and one recorder = one mosaic.
            recorder = RecordVideo(
                raw_env, video_folder=str(output / "videos" / f"wave_{wave_id:02d}"),
                episode_trigger=lambda episode: episode == 0, video_length=0,
                name_prefix=f"wave_{wave_id:02d}", disable_logger=True,
            )
            env = IsaacLabWrapper(recorder)
            if agent is None:
                # Agent construction reseeds globally, so build it before the wave seed.
                agent = load_agent(env, cfg, checkpoint)
            raw_env.seed(args.seed + wave_id)
            frames = []
            finished = torch.zeros(args.num_envs, dtype=torch.bool, device=raw_env.device)
            last_progress = time.monotonic()
            publish_progress(output, "evaluating", wave=wave_id, total_waves=len(waves),
                             step=0, total_steps=horizon, completed_episodes=wave_id * args.num_envs)
            try:
                # Full reset of all four envs; the reset frame starts the recording.
                obs, _, infos = env.reset()
                with torch.no_grad():
                    for step in range(horizon):
                        if stop_requested():
                            raise InterruptedError("ARL stop requested.")
                        if not simulation_app.is_running():
                            raise RuntimeError("ARL play interrupted.")
                        actions, _, _ = agent.act(obs, infos, timestep=step, deterministic=True)
                        obs, _, _, terminated, truncated, infos = env.step(actions)
                        # Pre-reset snapshot of this step; later episodes are sliced off in metrics.
                        frames.append(infos["arl_metrics"])
                        finished |= (terminated | truncated).reshape(-1)
                        now = time.monotonic()
                        if now - last_progress >= 30:
                            publish_progress(output, "evaluating", wave=wave_id,
                                             total_waves=len(waves), step=step + 1,
                                             total_steps=horizon,
                                             completed_episodes=wave_id * args.num_envs + int(finished.sum()),
                                             elapsed_s=now - started)
                            last_progress = now
                        if finished.all():
                            break
                if not finished.all():
                    raise RuntimeError("Incomplete evaluation wave.")
            finally:
                # Flush the (possibly partial) mosaic video even on stop or failure.
                if recorder.recording:
                    recorder.stop_recording()
            publish_progress(output, "exporting_wave", wave=wave_id, total_waves=len(waves),
                             step=step + 1, total_steps=horizon,
                             completed_episodes=(wave_id + 1) * args.num_envs,
                             elapsed_s=time.monotonic() - started)
            save_wave_results(frames, output, wave_id, args.seed + wave_id, scenarios, dt, criteria)
            publish_progress(output, "evaluating", wave=wave_id + 1, total_waves=len(waves),
                             completed_episodes=(wave_id + 1) * args.num_envs,
                             elapsed_s=time.monotonic() - started)
    except InterruptedError:
        publish_progress(output, "stopped", elapsed_s=time.monotonic() - started)
        raise
    except BaseException as error:
        publish_progress(output, "failed", error=repr(error), elapsed_s=time.monotonic() - started)
        raise
    finally:
        raw_env.close()
    publish_progress(output, "finished", wave=len(waves), total_waves=len(waves),
                     completed_episodes=len(waves) * args.num_envs,
                     elapsed_s=time.monotonic() - started)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
