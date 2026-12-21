import json
import os
import time
from pathlib import Path


def write_json(path, data):
    """Publish a complete JSON snapshot atomically on the same filesystem."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
    os.replace(temporary, path)


def read_json(path):
    """Read an atomic snapshot, allowing a stage that has not started writing."""
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {}


def publish_progress(directory, state, **fields):
    """Expose actual simulator progress and its timestamp to the supervisor."""
    path = Path(directory) / "progress.json"
    previous = read_json(path)
    write_json(path, {**previous, **fields, "state": state, "updated_at": time.time()})


def stop_requested():
    """Check the stop sentinel belonging to the current supervised child."""
    sentinel = os.environ.get("ARL_STOP_FILE")
    return bool(sentinel and Path(sentinel).exists())
