"""Experiment bookkeeping shared by Codex and the stage supervisor."""

import argparse
import csv
import json
import math
import shlex
import shutil
import subprocess
import time
from collections import deque
from pathlib import Path

from .progress import read_json, write_json


REVIEW_FILES = ("codex_analysis.md", "claude_analysis.md", "codex_critique.md",
                "claude_critique.md", "resolution.md")
ACTIVE = {"starting", "running", "stopping", "verifying_artifacts"}


def attempts(experiment):
    """Read all attempt records in creation order, including incomplete stages."""
    return [(trial, read_json(trial / "train" / "stage_status.json"),
             read_json(trial / "play" / "stage_status.json"))
            for trial in sorted(experiment.glob("trial_*")) if trial.is_dir()]


def reviewed(trial):
    """Require evaluation evidence and both agents' review before retraining."""
    files = [trial / "analysis.md", trial / "decision.json",
             *(trial / "review" / name for name in REVIEW_FILES)]
    return all(path.is_file() and path.stat().st_size for path in files)


def selected_best(experiment, records):
    """Resolve the latest reviewed best decision to its verified checkpoint."""
    best = None
    for trial, _, play in records:
        selected = read_json(trial / "decision.json").get("best_trial")
        if play.get("state") != "succeeded" or not reviewed(trial) or not selected:
            continue
        selected_dir = experiment / selected
        trained = read_json(selected_dir / "train" / "stage_status.json")
        evaluated = read_json(selected_dir / "play" / "stage_status.json")
        if (selected_dir.parent == experiment and trained.get("state") == "succeeded"
                and evaluated.get("state") == "succeeded" and reviewed(selected_dir)):
            best = {"trial": selected, "checkpoint": trained["checkpoint"],
                    "weights": read_json(selected_dir / "weights.json"),
                    "protocol_version": evaluated.get("protocol_version"),
                    "smoke_test": bool(read_json(experiment / "protocol.json").get("smoke_test"))}
    return best


def confirmations(trial):
    """Read the separate seed-confirmation stages without counting them as training."""
    return [(folder, read_json(folder / "stage_status.json"))
            for folder in sorted((trial / "confirmation").glob("seed_*"))
            if folder.is_dir() and "_attempt_" not in folder.name]


def reevaluations(trial):
    """Read evaluation-only replays of a checkpoint under later protocol versions."""
    return [(folder, read_json(folder / "stage_status.json"))
            for folder in sorted(trial.glob("reeval_v*"))
            if folder.is_dir() and "_attempt_" not in folder.name]


def experiment_status(experiment):
    """Reconstruct successful training count and consecutive errors from durable records."""
    protocol = read_json(experiment / "protocol.json")
    records = attempts(experiment)
    successes = sum(train.get("state") == "succeeded" for _, train, _ in records)
    acknowledged = read_json(experiment / "resume.json").get("after_trial", "")
    errors = 0
    for trial, train, _ in records:
        if trial.name <= acknowledged:
            continue
        state = train.get("state")
        if state == "failed":
            errors += 1
        elif state in {"succeeded", "interrupted"}:
            errors = 0
    active = next(((trial.name, stage["stage"]) for trial, train, play in records
                   for stage in (train, play, *(info for _, info in confirmations(trial)),
                                 *(info for _, info in reevaluations(trial)))
                   if stage.get("state") in ACTIVE), None)
    pending = [trial.name for trial, train, play in records
               if train.get("state") == "succeeded"
               and (play.get("state") != "succeeded" or not reviewed(trial))]
    limit = protocol.get("n", 6)
    best = selected_best(experiment, records)
    pending_confirmations = []
    if successes >= limit and not pending and best is not None:
        # Baseline = first successful training under the active protocol (falls back to the first overall).
        succeeded = [(trial, train) for trial, train, _ in records if train.get("state") == "succeeded"]
        baseline = next((trial.name for trial, train in succeeded
                         if train.get("protocol_version") == protocol.get("version")), succeeded[0][0].name)
        for trial_name in dict.fromkeys((baseline, best["trial"])):
            for seed in protocol.get("confirmation_seeds", []):
                path = experiment / trial_name / "confirmation" / f"seed_{seed}" / "stage_status.json"
                if read_json(path).get("state") != "succeeded":
                    pending_confirmations.append({"trial": trial_name, "seed": seed})
    if errors >= 2 or (experiment / "DEBUG_STOP").exists():
        state = "awaiting_debugging"
    elif (experiment / "STOP").exists():
        state = "awaiting_user_feedback"
    elif active:
        state = "running"
    elif pending:
        state = "awaiting_evaluation_or_review"
    elif successes >= limit and best is None:
        state = "awaiting_best_selection"
    elif pending_confirmations:
        state = "awaiting_confirmation"
    elif successes >= limit:
        state = "awaiting_user_feedback"
    else:
        state = "ready"
    return {
        "state": state, "successful_trainings": successes, "n": limit,
        "attempted_trainings": sum(bool(train) for _, train, _ in records),
        "consecutive_train_errors": errors, "active": active,
        "pending_trials": pending, "protocol_version": protocol.get("version"),
        "pending_confirmations": pending_confirmations,
        "updated_at": time.time(),
    }


def write_debug_consult(root, experiment, records):
    """Persist both consecutive failures and a fresh debugging consultation."""
    failures = [(trial, train) for trial, train, _ in records
                if train.get("state") == "failed"][-2:]
    lines = ["# ARL 학습 오류 디버깅", "", "## Conclusion", "",
             "연속 2회 학습 오류로 ARL을 중단했다. 실패한 학습은 성공 횟수에 포함하지 않는다.",
             "현재 원인과 해결 방향을 사용자와 검토한 뒤 재개한다.", "",
             "## Logic", ""]
    for trial, train in failures:
        lines.extend([f"### {trial.name}", "",
                      f"- 오류: {train.get('reason')}",
                      f"- 종료 코드: {train.get('exit_code')}",
                      f"- 진행 상태: {train.get('progress')}",
                      f"- 로그: {train.get('log')}", ""])
        log = Path(train["log"]) if train.get("log") else trial / "train" / "train.log"
        if log.is_file():
            with log.open(errors="replace") as stream:
                tail = "".join(deque(stream, maxlen=80))
            lines.extend(["```text", tail.rstrip(), "```", ""])
    lines.extend(["## Code", "",
                  "위 traceback 및 실패 단계에 맞춰 수정 후보를 확인한다. 실제 오류 원인이 "
                  "확정될 때까지 reward weight와 학습 코드를 임의로 변경하지 않는다.", "",
                  "실패 당시 실행 명령 (재현할 때는 새 output 디렉터리 사용)", ""])
    for _, train in failures:
        if train.get("command"):
            lines.extend(["```bash", shlex.join(train["command"]), "```", ""])
    lines.extend(["사용자와 관련 파일 및 line을 확인한 뒤 concrete fix와 검증 명령을 "
                  "이 consultation에 작성하고 승인 후 재개한다.", ""])
    content = "\n".join(lines)
    (root / "consult.md").write_text(content)
    (experiment / "debug_consult.md").write_text(content)
    (experiment / "DEBUG_STOP").touch()


def write_comparison(experiment, records):
    """Aggregate evaluated scenario metrics and weights without mixing protocol versions."""
    rows = []
    for trial, train, play in records:
        if play.get("state") != "succeeded":
            continue
        weights = read_json(trial / "weights.json")
        for folder, evaluation in [(trial / "play", play), *confirmations(trial), *reevaluations(trial)]:
            if evaluation.get("state") != "succeeded":
                continue
            kind = {"play": "primary"}.get(folder.name, "reevaluation"
                                           if folder.name.startswith("reeval_") else "confirmation")
            with (folder / "summary.csv").open(newline="") as stream:
                for row in csv.DictReader(stream):
                    rows.append({"trial": trial.name,
                                 "protocol_version": evaluation.get("protocol_version"),
                                 "evaluation_seed": evaluation.get("evaluation_seed"),
                                 "evaluation_kind": kind,
                                 **row, **weights})
    if rows:
        cols = list(dict.fromkeys(key for row in rows for key in row))
        with (experiment / "comparison.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=cols)
            writer.writeheader()
            writer.writerows(rows)
        # Re-evaluations sit beside primary plays of their protocol version.
        plot_comparison(experiment, [row for row in rows
                                     if row["evaluation_kind"] in ("primary", "reevaluation")])
    best = selected_best(experiment, records)
    if best is not None:
        write_json(experiment / "best.json", best)
    return best


def plot_comparison(experiment, rows):
    """Plot mean scenario trends separately for each evaluation protocol."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    data = pd.DataFrame(rows)
    data["mean"] = pd.to_numeric(data["mean"], errors="coerce")
    versions = data["protocol_version"].unique()
    metrics = (("episodes", "velocity_rmse_mps"), ("episodes", "tilt_rms_rad"),
               ("episodes", "failed"), ("segments", "gait_score"))
    for version in versions:
        frame = data[data["protocol_version"] == version]
        # Add the new cadence and shoulder diagnostics only when available.
        extra = tuple(("segments", metric) for metric in (
            "left_cadence_hz", "right_cadence_hz", "swing_s_asymmetry",
            "left_shoulder_pitch_range_rad", "right_shoulder_pitch_range_rad",
            "shoulder_pitch_lr_corr") if metric in set(frame["metric"]))
        panels = metrics + extra if int(version) >= 2 else metrics
        fig, axes = plt.subplots(math.ceil(len(panels) / 2), 2,
                                 figsize=(12, 4 * math.ceil(len(panels) / 2)))
        for ax in axes.ravel()[len(panels):]:
            ax.set_visible(False)
        for ax, (table, metric) in zip(axes.ravel(), panels):
            selected = frame[(frame["table"] == table) & (frame["metric"] == metric)]
            if table == "segments":
                selected = selected[selected["mode"] == "moving"]
            for scenario, group in selected.groupby("scenario"):
                ax.plot(group["trial"], group["mean"], color="0.6", alpha=0.35, marker=".")
            average = selected.groupby("trial")["mean"].mean()
            ax.plot(average.index, average.values, color="tab:blue", marker="o",
                    label="Equal-weight scenario mean")
            ax.set_title(metric)
            ax.tick_params(axis="x", rotation=30)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.suptitle(f"ARL protocol {version} — scenario trends")
        fig.tight_layout()
        fig.savefig(experiment / f"comparison_v{version}.png", dpi=150)
        plt.close(fig)


def write_report(experiment, status, records, best):
    """Assemble an up-to-date report from every attempt and its review evidence."""
    smoke = read_json(experiment / "protocol.json").get("smoke_test", False)
    lines = ["# Automatic RL 동작 검증 보고서" if smoke else "# Automatic RL 실험 보고서",
             "", f"- 상태: {status['state']}",
             f"- 성공 학습: {status['successful_trainings']}/{status['n']}",
             f"- 전체 시도: {status['attempted_trainings']}",
             f"- 연속 학습 오류: {status['consecutive_train_errors']}",
             f"- Protocol version: {status['protocol_version']}", "",
             "[실험 조건](protocol.json) · [비교 데이터](comparison.csv) · [소스 스냅샷](source_snapshot)", ""]
    if best:
        label = "검증용 checkpoint" if smoke else "Best trial"
        lines.extend([f"**{label}: {best['trial']}**", "",
                      f"- Checkpoint: {best['checkpoint']}",
                      f"- Weight: {best['weights']}", ""])
    for trial, train, play in records:
        lines.extend([f"## {trial.name}", "",
                      f"- Train: {train.get('state', 'pending')}"
                      f" ({train.get('elapsed_s', 0):.1f} s)",
                      f"- Play: {play.get('state', 'pending')}",
                      f"- [Proposal]({trial.name}/proposal.json)"])
        for stage in (train, play):
            if stage.get("reason"):
                lines.append(f"- {stage['stage']} 오류: {stage['reason']}")
        for relative in ("weights.json", "train/stage_status.json", "train/metrics.csv", "train/plots",
                         "train/videos", "play/stage_status.json", "play/summary.csv", "play/episodes.csv",
                         "play/trajectory.csv", "play/segments.csv", "play/recovery.csv", "play/plots",
                         "play/videos", *(f"review/{name}" for name in REVIEW_FILES),
                         "analysis.md", "decision.json"):
            if (trial / relative).exists():
                lines.append(f"- [{relative}]({trial.name}/{relative})")
        for folder, info in confirmations(trial):
            relative = folder.relative_to(experiment)
            lines.append(f"- Confirmation seed {info.get('evaluation_seed')}: {info.get('state')} "
                         f"[summary]({relative}/summary.csv) · [videos]({relative}/videos)")
        for folder, info in reevaluations(trial):
            relative = folder.relative_to(experiment)
            lines.append(f"- Re-evaluation protocol v{info.get('protocol_version')}: {info.get('state')} "
                         f"[summary]({relative}/summary.csv) · [videos]({relative}/videos)")
        lines.append("")
        if (trial / "analysis.md").is_file():
            lines.extend([(trial / "analysis.md").read_text(), ""])
    (experiment / "REPORT.md").write_text("\n".join(lines))


def refresh(root, experiment):
    """Update the experiment report and stop immediately on the second train error."""
    status = experiment_status(experiment)
    records = attempts(experiment)
    if status["consecutive_train_errors"] >= 2 and not (experiment / "DEBUG_STOP").exists():
        write_debug_consult(root, experiment, records)
    best = write_comparison(experiment, records)
    status["best_trial"] = best["trial"] if best else None
    write_json(experiment / "status.json", status)
    write_report(experiment, status, records, best)
    return status


def initialize(root, experiment, protocol):
    """Freeze the initial protocol and relevant source tree for reproducibility."""
    experiment.mkdir(parents=True, exist_ok=False)
    (experiment / "protocols").mkdir()
    (experiment / "feedback.md").touch()
    write_json(experiment / "protocol.json", protocol)
    write_json(experiment / "protocols" / f"protocol_v{protocol['version']:03d}.json", protocol)
    source = experiment / "source_snapshot"
    shutil.copytree(root / "src" / "nominal_policy", source / "nominal_policy",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "logs"))
    for name, command in (("revision.txt", ["git", "rev-parse", "HEAD"]),
                          ("submodules.txt", ["git", "submodule", "status"]),
                          ("working_tree.diff", ["git", "diff", "--", "src"])):
        result = subprocess.run(command, cwd=root, text=True, capture_output=True, check=True)
        (source / name).write_text(result.stdout)
    refresh(root, experiment)


def create_trial(root, experiment, proposal):
    """Allocate a fresh attempt only when the previous review and budget permit it."""
    status = refresh(root, experiment)
    if status["state"] != "ready":
        raise RuntimeError(f"Cannot start a trial: {status['state']}")
    if not isinstance(proposal.get("weights"), dict):
        raise ValueError("Proposal requires a weights object.")
    records = attempts(experiment)
    if records and not records[-1][1]:
        raise RuntimeError("An unlaunched trial already exists.")
    index = max((int(trial.name.split("_")[1]) for trial, _, _ in records), default=-1) + 1
    trial = experiment / f"trial_{index:03d}"
    trial.mkdir()
    proposal["protocol_version"] = status["protocol_version"]
    write_json(trial / "proposal.json", proposal)
    return trial


def resume(root, experiment):
    """Clear the stop state only after an explicit user-authorized resume command."""
    status = experiment_status(experiment)
    if status["active"]:
        raise RuntimeError("An owned stage is still active.")
    records = attempts(experiment)
    write_json(experiment / "resume.json",
               {"after_trial": records[-1][0].name if records else "", "time": time.time()})
    for name in ("STOP", "DEBUG_STOP"):
        sentinel = experiment / name
        if sentinel.exists():
            sentinel.rename(experiment / f"{name}.{time.time_ns()}")
    return refresh(root, experiment)


def revise_protocol(root, experiment, protocol, feedback):
    """Version user-approved changes while retaining the original experiment evidence."""
    if experiment_status(experiment)["active"]:
        raise RuntimeError("Stop the active stage before revising the protocol.")
    previous = read_json(experiment / "protocol.json")
    protocol = {**previous, **protocol, "version": previous["version"] + 1}
    if type(protocol["n"]) is not int or protocol["n"] <= 0:
        raise ValueError("n must be a positive integer.")
    write_json(experiment / "protocols" / f"protocol_v{protocol['version']:03d}.json", protocol)
    write_json(experiment / "protocol.json", protocol)
    with (experiment / "feedback.md").open("a") as stream:
        stream.write(f"\n## Protocol v{protocol['version']} — {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n"
                     f"{feedback}\n")
    return refresh(root, experiment)


def main():
    """Manage protocol, trial allocation, reports, and authorized resumption."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init")
    init.add_argument("--protocol", type=Path, required=True)
    init.add_argument("--n", type=int, default=None)
    trial = sub.add_parser("new-trial")
    trial.add_argument("--proposal", type=Path, required=True)
    sub.add_parser("refresh")
    sub.add_parser("resume")
    revise = sub.add_parser("revise")
    revise.add_argument("--protocol", type=Path, required=True)
    revise.add_argument("--feedback", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    experiment = args.experiment.resolve()
    if args.command == "init":
        protocol = read_json(args.protocol)
        protocol.setdefault("n", 6)
        protocol.setdefault("version", 1)
        if args.n is not None:
            protocol["n"] = args.n
        if type(protocol["n"]) is not int or protocol["n"] <= 0:
            raise ValueError("n must be a positive integer.")
        initialize(root, experiment, protocol)
    elif args.command == "new-trial":
        print(create_trial(root, experiment, read_json(args.proposal)))
    elif args.command == "resume":
        print(json.dumps(resume(root, experiment), indent=2))
    elif args.command == "revise":
        print(json.dumps(revise_protocol(root, experiment, read_json(args.protocol),
                                         args.feedback), indent=2))
    else:
        print(json.dumps(refresh(root, experiment), indent=2))


if __name__ == "__main__":
    main()
