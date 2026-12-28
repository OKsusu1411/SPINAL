import argparse
import csv
import fcntl
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from .artifacts import export_train_metrics, verify_videos
from .experiment import experiment_status, refresh
from .progress import read_json, write_json


def stop_child(process, sentinel):
    """Request graceful cleanup, then signal only the owned process group."""
    sentinel.touch()
    try:
        return process.wait(timeout=120)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        return process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return process.wait()


def run_command(root, script, arguments, directory, stop_file, timeout, status):
    """Supervise a simulator child and return only after confirmed process exit."""
    if timeout <= 0:
        raise TimeoutError("ARL time budget exhausted.")
    if stop_file.exists():
        raise InterruptedError("ARL stop requested before launch.")
    script_path = root / script
    execution_dir = script_path.parent.parent
    command = [sys.executable, "-u", str(script_path), *map(str, arguments)]
    sentinel = directory / "STOP_CHILD"
    env = {**os.environ, "ARL_STOP_FILE": str(sentinel)}
    started = time.monotonic()
    status_path = directory / "stage_status.json"
    log = directory / f"{status['stage']}.log"
    status.update(command=command, cwd=str(execution_dir), log=str(log), state="starting")
    write_json(status_path, status)
    with log.open("x") as stream:
        process = subprocess.Popen(command, cwd=execution_dir, env=env, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        status.update(child_pid=process.pid, state="running")
        write_json(status_path, status)
        last_report = 0.0
        try:
            while process.poll() is None:
                elapsed = time.monotonic() - started
                if stop_file.exists():
                    status.update(state="stopping", reason="user_interrupt")
                    write_json(status_path, status)
                    status["exit_code"] = stop_child(process, sentinel)
                    raise InterruptedError("ARL stop requested.")
                if elapsed >= timeout:
                    status.update(state="stopping", reason="time_budget")
                    write_json(status_path, status)
                    status["exit_code"] = stop_child(process, sentinel)
                    raise TimeoutError("ARL stage time budget exhausted.")
                if elapsed - last_report >= 30:
                    progress = read_json(directory / "progress.json")
                    age = time.time() - progress.get("updated_at", status["started_at"])
                    status.update(elapsed_s=elapsed, progress=progress, heartbeat_age_s=age,
                                  health="stale" if age > 600 else "active")
                    write_json(status_path, status)
                    print(
                        f"{status['stage']}: {progress.get('state', 'initializing')} "
                        f"step={progress.get('step', '-')}/{progress.get('total_steps', '-')} "
                        f"wave={progress.get('wave', '-')} "
                        f"eta_s={progress.get('eta_s', '-')} "
                        f"reward={progress.get('reward', '-')} "
                        f"episode_steps={progress.get('episode_steps', '-')} "
                        f"kl={progress.get('approx_kl', '-')} "
                        f"heartbeat_age_s={age:.0f}", flush=True,
                    )
                    last_report = elapsed
                time.sleep(1)
            status["exit_code"] = process.returncode
            status["progress"] = read_json(directory / "progress.json")
            if (stop_file.exists() and status["progress"].get("state") != "finished"
                    or process.returncode in {-signal.SIGINT, 130}):
                raise InterruptedError("ARL stop requested.")
            if process.returncode != 0:
                raise subprocess.CalledProcessError(process.returncode, command)
        finally:
            # Avoid leaving a GPU process behind after a supervisor exception.
            if process.poll() is None:
                status["exit_code"] = stop_child(process, sentinel)
            status["elapsed_s"] = time.monotonic() - started


def require_files(directory, names):
    """Reject absent or empty required artifacts."""
    for name in names:
        path = directory / name
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty artifact: {path}")


def train_trial(root, trial, protocol, directory, stop_file, timeout, status):
    """Train with the trial's frozen weights, then validate its final artifacts."""
    weights = trial / "weight_overrides.json"
    proposal = read_json(trial / "proposal.json")
    write_json(weights, proposal["weights"])
    run_command(root, "src/nominal_policy/main/train.py",
                ["--task", "G1-gait", "--algorithm", "MAPPO", "--model", "Shared",
                 "--seed", protocol["train_seed"], "--num_envs", protocol["train_envs"],
                 "--arl-weights", weights, "--train-steps", protocol["train_steps"],
                 "--output-dir", directory, "--video", "--video_length", 500],
                directory, stop_file, timeout, status)
    progress = read_json(directory / "progress.json")
    target = protocol["train_steps"]
    if progress.get("state") != "finished" or progress.get("step") != target:
        raise RuntimeError("Training did not reach the required final step.")
    checkpoint = directory / f"agent_{target}.pt"
    require_files(directory, [checkpoint.name, "weights.json"])
    # Validate the effective configuration against the submitted candidate.
    actual = read_json(directory / "weights.json")
    for key, value in proposal["weights"].items():
        if actual.get(key) != value:
            raise RuntimeError(f"Reward parameter mismatch: {key}")
    status["state"] = "verifying_artifacts"
    write_json(directory / "stage_status.json", status)
    export_train_metrics(root, directory)
    require_files(directory, ["metrics.csv"])
    with (directory / "metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
        if max(int(row["step"]) for row in rows) != target:
            raise RuntimeError("Training metrics are missing the final step.")
    essential = {"Optimization / policy_loss", "Optimization / value_loss",
                 "Optimization / entropy_loss", "Optimization / approx_kl",
                 "Reward / Instantaneous reward (mean)"}
    final_metrics = {row["tag"]: float(row["value"]) for row in rows
                     if int(row["step"]) == target and row["tag"] in essential}
    if final_metrics.keys() != essential or not all(map(math.isfinite, final_metrics.values())):
        raise RuntimeError("Final essential training metrics are missing or non-finite.")
    if not list((directory / "plots").rglob("*.png")):
        raise RuntimeError("Training plots missing.")
    videos = verify_videos(directory / "videos")
    if target >= 4000 and len(videos) != 5:
        raise RuntimeError("Expected five training video clips.")
    write_json(trial / "weights.json", actual)
    status["checkpoint"] = str(checkpoint)


def play_trial(root, trial, protocol, directory, stop_file, timeout, status):
    """Evaluate the verified train checkpoint and validate each planned episode."""
    trained = read_json(trial / "train" / "stage_status.json")
    if trained.get("state") != "succeeded":
        raise RuntimeError("Play requires a verified training result.")
    checkpoint = Path(trained["checkpoint"])
    run_command(root, "src/nominal_policy/main/play_arl.py",
                ["--checkpoint", checkpoint, "--output-dir", directory,
                 "--task", "G1-gait", "--seed", protocol["eval_seed"],
                 "--num_envs", protocol["eval_envs"],
                 "--protocol", trial.parent / "protocol.json"],
                directory, stop_file, timeout, status)
    status["state"] = "verifying_artifacts"
    write_json(directory / "stage_status.json", status)
    verify_play_artifacts(directory, protocol)


def verify_play_artifacts(directory, protocol):
    """Validate complete play evidence: one episode per env from a single reset (protocol v5)."""
    envs = protocol["eval_envs"]
    if protocol.get("eval_episodes") != 1:
        raise RuntimeError("Evaluation expects exactly one episode per environment.")
    waves = 1
    progress = read_json(directory / "progress.json")
    if (progress.get("state") != "finished" or progress.get("wave") != waves
            or progress.get("completed_episodes") != envs):
        raise RuntimeError("Play did not complete all planned episodes.")
    require_files(directory, ["trajectory.csv", "episodes.csv", "segments.csv",
                              "recovery.csv", "summary.csv", "summary.json",
                              "scenario_manifest.json"])
    with (directory / "episodes.csv").open(newline="") as stream:
        episodes = [(int(row["wave_id"]), int(row["env_id"])) for row in csv.DictReader(stream)]
    expected = [(wave, env) for wave in range(waves) for env in range(envs)]
    if sorted(episodes) != expected:
        raise RuntimeError("Evaluation episode IDs are incomplete or duplicated.")
    plots = ["tracking.png", "gait.png", "action_rate.png", "episode_distributions.png"]
    if protocol.get("version", 1) >= 2:
        plots.append("upper_body.png")
        with (directory / "segments.csv").open(newline="") as stream:
            columns = csv.DictReader(stream).fieldnames or []
        required = {"left_shoulder_pitch_range_rad", "right_shoulder_pitch_range_rad",
                    "shoulder_pitch_lr_corr"}
        if not required.issubset(columns):
            raise RuntimeError("Upper-body segment metrics are missing.")
    for wave in range(waves):
        verify_videos(directory / "videos" / f"wave_{wave:02d}")
        if protocol.get("evaluation_reset_velocity"):
            initial = read_json(directory / f"initial_velocity_wave_{wave:02d}.json")
            if len(initial) != envs or any(len(row) != 6 or not all(map(math.isfinite, row)) for row in initial):
                raise RuntimeError("Invalid initial root velocity evidence.")
        for env in range(envs):
            require_files(directory / "plots" / f"wave_{wave:02d}" / f"env_{env}", plots)


def run_stage(root, experiment, trial, stage, timeout, seed=None):
    """Serialize stage execution and reject launches after a stop or exhausted budget."""
    with (experiment / ".stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = experiment_status(experiment)
        if state["state"] in {"awaiting_debugging", "awaiting_user_feedback", "running"}:
            raise RuntimeError(f"ARL stage blocked: {state['state']}")
        if stage == "train" and state["state"] != "ready":
            raise RuntimeError("Finish the previous evaluation and review before training.")
        if stage == "confirm":
            if {"trial": trial.name, "seed": seed} not in state["pending_confirmations"]:
                raise RuntimeError("Confirmation is not pending for this checkpoint and seed.")
            directory = trial / "confirmation" / f"seed_{seed}"
            directory.parent.mkdir(exist_ok=True)
        elif stage == "reeval":
            # Evaluation-only replay of an earlier checkpoint under the current protocol.
            version = read_json(experiment / "protocol.json")["version"]
            played = read_json(trial / "play" / "stage_status.json")
            if read_json(trial / "train" / "stage_status.json").get("state") != "succeeded":
                raise RuntimeError("Re-evaluation requires a verified training result.")
            if played.get("state") == "succeeded" and played.get("protocol_version", 0) >= version:
                raise RuntimeError("Primary play already uses the current protocol.")
            directory = trial / f"reeval_v{version:03d}"
        else:
            directory = trial / stage
        if stage != "train" and directory.exists():
            previous = read_json(directory / "stage_status.json")
            if previous.get("state") in {"failed", "interrupted"}:
                directory.rename(directory.with_name(f"{directory.name}_attempt_{time.time_ns()}"))
        _run_stage(root, experiment, trial, stage, timeout, directory, seed)


def _run_stage(root, experiment, trial, stage, timeout, directory, seed):
    """Create a unique stage and record success, interruption, or failure."""
    protocol = read_json(experiment / "protocol.json")
    stop_file = experiment / "STOP"
    if stage == "confirm":
        protocol["eval_seed"] = seed
    directory.mkdir(exist_ok=False)
    status = {
        "stage": stage, "state": "starting", "supervisor_pid": os.getpid(),
        "started_at": time.time(), "exit_code": None,
        "protocol_version": protocol["version"],
    }
    if stage != "train":
        status["evaluation_seed"] = protocol["eval_seed"]
    write_json(directory / "stage_status.json", status)
    try:
        refresh(root, experiment)
        function = train_trial if stage == "train" else play_trial
        function(root, trial, protocol, directory, stop_file, timeout, status)
        status["state"] = "succeeded"
    except (InterruptedError, KeyboardInterrupt) as exc:
        if isinstance(exc, KeyboardInterrupt):
            stop_file.touch()
        status.update(state="interrupted", reason=str(exc))
        raise
    except Exception as exc:
        status.update(state="failed", reason=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        # Recover partial TensorBoard evidence even when training was interrupted.
        if stage == "train" and status["state"] != "succeeded":
            if not (directory / "metrics.csv").exists():
                try:
                    export_train_metrics(root, directory)
                except Exception as exc:
                    status["partial_export_error"] = str(exc)
        status.update(ended_at=time.time(),
                      progress=read_json(directory / "progress.json"))
        write_json(directory / "stage_status.json", status)
        refresh(root, experiment)


def main():
    """Run one requested ARL stage from a terminal or background shell."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--trial", required=True)
    parser.add_argument("--stage", choices=["train", "play", "confirm", "reeval"], required=True)
    parser.add_argument("--seed", type=int, help="Required confirmation seed for --stage confirm.")
    parser.add_argument("--timeout", type=float, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    experiment = args.experiment.resolve()
    trial = experiment / args.trial
    if trial.parent != experiment or not trial.is_dir():
        raise ValueError("Select an existing trial directory.")
    if (args.stage == "confirm") != (args.seed is not None):
        parser.error("--seed is required for confirmation and unsupported for train/play.")
    run_stage(root, experiment, trial, args.stage, args.timeout, args.seed)


if __name__ == "__main__":
    main()
