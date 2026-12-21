import importlib.util
import json
import math
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

def export_train_metrics(root, train_dir):
    """Convert the recorded TensorBoard scalars into CSV and grouped plots."""
    train_dir = Path(train_dir)
    script = Path(root) / "AISL-RL/src/lib/utils/tensorboard_utils.py"
    spec = importlib.util.spec_from_file_location("arl_tensorboard_utils", script)
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    files = utils.find_event_files(train_dir)
    if not files:
        raise RuntimeError("Training exported no TensorBoard events.")
    df = utils.read_scalars_from_event_files(files, only_common_tags=False)
    if df.empty:
        raise RuntimeError("Training exported no scalar metrics.")
    df.to_csv(train_dir / "metrics.csv", index=False)
    utils.plot_prefix_statistics(
        {"train": files}, train_dir / "plots",
        prefixes=["Episode", "Reward", "Task Reward", "Task Penalty",
                  "Diagnostics", "Weighted", "Optimization", "Physical"],
        only_common_tags=False, show=False,
    )


def verify_videos(directory):
    """Probe each MP4 and reject missing or invalid video streams."""
    videos = sorted(Path(directory).glob("*.mp4"))
    if not videos:
        raise RuntimeError(f"No videos produced in {directory}")
    for video in videos:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height,duration", "-of", "json", str(video)],
            capture_output=True, text=True, check=True, timeout=30,
        )
        streams = json.loads(result.stdout)["streams"]
        if not streams or not streams[0]["width"] or not streams[0]["height"]:
            raise RuntimeError(f"Invalid video: {video}")
        duration = float(streams[0].get("duration", 0))
        if not math.isfinite(duration) or duration <= 0:
            raise RuntimeError(f"Empty video: {video}")
    return videos
