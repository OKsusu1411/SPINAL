"""Run an ARL stage in a visible Herdr pane and wake its controlling agent (Codex or Claude)."""

import argparse
import fcntl
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

from .progress import read_json, write_json


def require_herdr():
    """Require a real managed pane before interacting with Herdr."""
    if os.environ.get("HERDR_ENV") != "1" or not os.environ.get("HERDR_PANE_ID"):
        raise RuntimeError("Run this command inside a Herdr-managed pane.")


def herdr_result(*arguments):
    """Read a successful JSON response from the local Herdr session."""
    require_herdr()
    result = subprocess.run(["herdr", *arguments], capture_output=True, text=True,
                            check=True, timeout=15)
    return json.loads(result.stdout)["result"]


# Agents that may control an ARL round; the other one is the reviewer.
CONTROLLERS = ("codex", "claude")


def agent_identity(target, kind=None):
    """Identify the live foreground controller process, including its terminal and PID.

    `kind` pins the expected agent type. Codex identities keep the legacy
    `codex_pid` key so events recorded before Claude support still match.
    """
    agent = herdr_result("agent", "get", target)["agent"]
    found = agent.get("agent")
    if found not in CONTROLLERS or (kind is not None and found != kind):
        raise RuntimeError(f"The ARL resume target must be a {kind or ' or '.join(CONTROLLERS)} agent.")
    pane = agent["pane_id"]
    process = herdr_result("pane", "process-info", "--pane", pane)["process_info"]
    pids = [item["pid"] for item in process["foreground_processes"]
            if item.get("name") == found]
    if len(pids) != 1:
        raise RuntimeError(f"Cannot identify the foreground {found} process.")
    identity = {"pane_id": pane, "terminal_id": agent["terminal_id"],
                "foreground_process_group_id": process["foreground_process_group_id"]}
    if found == "codex":
        identity["codex_pid"] = pids[0]
    else:
        identity.update(agent=found, agent_pid=pids[0])
    return identity, agent["agent_status"]


def event_controller(event):
    """Return the controller kind recorded for an event (legacy events are Codex)."""
    return event["resume_identity"].get("agent", "codex")


def terminal_state(status, previous_start, returncode):
    """Require a fresh terminal record consistent with the supervisor exit."""
    state = status.get("state")
    if status.get("started_at") is None or status["started_at"] == previous_start:
        return "unresolved"
    if state not in {"succeeded", "failed", "interrupted"}:
        return "unresolved"
    if state == "succeeded":
        return state if returncode == 0 and status.get("exit_code") == 0 else "unresolved"
    return state if returncode != 0 else "unresolved"


def wait_supervisor(command, experiment):
    """Run the existing supervisor in the foreground and honor Ctrl-C safely."""
    cwd = Path(__file__).resolve().parents[1]
    process = subprocess.Popen(command, cwd=cwd)
    try:
        return process.wait()
    except KeyboardInterrupt:
        (experiment / "STOP").touch()
        return process.wait()


def run_and_record(experiment, trial, stage, timeout, resume_agent, seed=None):
    """Persist launch identity, wait for runner exit, and record completion evidence."""
    require_herdr()
    experiment = Path(experiment).resolve()
    if (experiment / "STOP").exists():
        raise InterruptedError("ARL stop requested before launch.")
    trial_path = experiment / trial
    if trial_path.parent != experiment or not trial_path.is_dir():
        raise ValueError("Select an existing trial directory.")
    protocol = read_json(experiment / "protocol.json")
    # Only the experiment's declared controller may receive completion events.
    controller = protocol.get("controller", "codex")
    identity, _ = agent_identity(resume_agent, controller)
    training_pane = os.environ["HERDR_PANE_ID"]
    if identity["pane_id"] == training_pane:
        raise RuntimeError("Use a separate foreground training pane.")

    events = experiment / "events"
    events.mkdir(exist_ok=True)
    event_id = uuid4().hex
    event_path = events / f"{event_id}.json"
    directory = trial_path / stage
    if stage == "confirm":
        directory = trial_path / "confirmation" / f"seed_{seed}"
    elif stage == "reeval":
        directory = trial_path / f"reeval_v{protocol['version']:03d}"
    status_path = directory / "stage_status.json"
    previous_start = read_json(status_path).get("started_at")
    event = {
        "id": event_id, "experiment": str(experiment), "trial": trial,
        "stage": stage, "seed": seed, "protocol_version": protocol["version"],
        "n": protocol["n"], "resume_agent": resume_agent, "resume_identity": identity,
        "training_pane": training_pane, "state": "running", "created_at": time.time(),
        "stage_status_path": str(status_path),
    }
    write_json(event_path, event)
    print(f"ARL completion event: {event_path}", flush=True)

    command = [sys.executable, "-m", "nominal_policy.arl.runner",
               "--experiment", str(experiment), "--trial", trial, "--stage", stage,
               "--timeout", str(timeout)]
    if seed is not None:
        command.extend(["--seed", str(seed)])
    try:
        returncode = wait_supervisor(command, experiment)
    except OSError as exc:
        event["launch_error"] = str(exc)
        returncode = None
    status = read_json(status_path)
    event.update(state=terminal_state(status, previous_start, returncode),
                 supervisor_exit_code=returncode, stage_status=status,
                 ended_at=time.time(), user_stop=(experiment / "STOP").exists())
    write_json(event_path, event)
    print(f"ARL stage result: {event['state']}", flush=True)
    return event_path


def event_record(path):
    """Validate that an event belongs to its recorded experiment."""
    path = Path(path).resolve()
    event = read_json(path)
    if not event or path != Path(event["experiment"]).resolve() / "events" / f"{event['id']}.json":
        raise ValueError("Invalid ARL completion event.")
    return event


def dispatch_event(event_path):
    """Wake the same idle agent once, preserving undelivered or ambiguous events."""
    require_herdr()
    event_path = Path(event_path).resolve()
    event = event_record(event_path)
    if event["state"] == "running":
        raise RuntimeError("The supervisor has not finished.")
    experiment = Path(event["experiment"])
    delivery = event_path.with_suffix(".delivery.json")
    acknowledgement = event_path.with_suffix(".ack.json")
    lock_path = event_path.with_suffix(".lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if acknowledgement.exists() or read_json(delivery).get("state") in {
            "attempting", "submitted", "pending_inspection"
        }:
            print("Event already submitted or requires acknowledgement inspection.", flush=True)
            return
        while True:
            if event.get("user_stop") or (experiment / "STOP").exists():
                write_json(delivery, {"state": "suppressed", "updated_at": time.time()})
                return
            try:
                identity, state = agent_identity(event["resume_agent"], event_controller(event))
                if identity != event["resume_identity"]:
                    raise RuntimeError("The recorded controller process has changed.")
            except (OSError, subprocess.SubprocessError, ValueError, KeyError, RuntimeError) as exc:
                write_json(delivery, {"state": "pending_agent", "reason": str(exc),
                                      "updated_at": time.time()})
                return
            if state in {"idle", "done"}:
                break
            if state != "working":
                write_json(delivery, {"state": "pending_agent", "agent_status": state,
                                      "updated_at": time.time()})
                return
            write_json(delivery, {"state": "waiting_for_idle", "updated_at": time.time()})
            time.sleep(5)

        # A submitted prompt is not an acknowledgement. Preserve ambiguous attempts.
        if (experiment / "STOP").exists():
            write_json(delivery, {"state": "suppressed", "updated_at": time.time()})
            return
        write_json(delivery, {"state": "attempting", "updated_at": time.time()})
        reviewer = "Codex" if event_controller(event) == "claude" else "Claude"
        ack_command = shlex.join([sys.executable, "-m", "nominal_policy.arl.herdr_stage",
                                  "--ack-event", str(event_path)])
        prompt = (
            f"ARL stage completion event: {event_path}. "
            f"Read the event, protocol and current status, then acknowledge with `{ack_command}`. "
            "Check STOP, stage identity, existing artifacts and pending stages before scheduling. "
            "Continue the user-authorized ARL workflow in the same visible Herdr training pane. "
            f"Follow the automatic-rl skill, including failure counts, {reviewer} review, and the five-minute "
            "health check before ending the next long-training turn. If this is a validation experiment, "
            "follow its continuation.md instead of starting research training from its checkpoint."
        )
        try:
            result = subprocess.run(["herdr", "agent", "prompt", event["resume_agent"], prompt],
                                    capture_output=True, text=True, timeout=15, check=False)
            record = {"state": "submitted" if result.returncode == 0 else "pending_inspection",
                      "returncode": result.returncode, "stdout": result.stdout,
                      "stderr": result.stderr}
        except (OSError, subprocess.SubprocessError) as exc:
            record = {"state": "pending_inspection", "reason": str(exc)}
        write_json(delivery, {**record, "updated_at": time.time()})
        print(f"ARL event delivery: {record['state']}", flush=True)


def acknowledge_event(event_path):
    """Record the original controller agent taking responsibility for an event."""
    require_herdr()
    event_path = Path(event_path).resolve()
    event = event_record(event_path)
    identity, _ = agent_identity(os.environ["HERDR_PANE_ID"], event_controller(event))
    if identity != event["resume_identity"]:
        raise RuntimeError("A different controller process cannot acknowledge this event.")
    if event["state"] == "running":
        raise RuntimeError("Cannot acknowledge a running event.")
    acknowledgement = event_path.with_suffix(".ack.json")
    with event_path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not acknowledgement.exists():
            write_json(acknowledgement, {"event_id": event["id"], "identity": identity,
                                        "acknowledged_at": time.time()})
    print(acknowledgement)


def main():
    """Launch a stage, retry a pending delivery, or acknowledge an event."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--ack-event", type=Path)
    modes.add_argument("--deliver-event", type=Path)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--trial")
    parser.add_argument("--stage", choices=["train", "play", "confirm", "reeval"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--resume-agent")
    args = parser.parse_args()
    require_herdr()
    if args.ack_event:
        acknowledge_event(args.ack_event)
    elif args.deliver_event:
        dispatch_event(args.deliver_event)
    else:
        if not all((args.experiment, args.trial, args.stage, args.timeout, args.resume_agent)):
            parser.error("Stage launch requires experiment, trial, stage, timeout and resume-agent.")
        if args.timeout <= 0 or (args.stage == "confirm") != (args.seed is not None):
            parser.error("Use positive timeout and specify seed only for confirmation.")
        event = run_and_record(args.experiment, args.trial, args.stage, args.timeout,
                               args.resume_agent, args.seed)
        dispatch_event(event)


if __name__ == "__main__":
    main()
