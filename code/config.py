import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def load_config(filename):
    path = ROOT / "configuration" / filename
    with path.open(encoding="utf-8") as file:
        config = json.load(file)

    name = config["RUN_NAME"] if filename == "pipeline.json" else config["run_name"]
    if not name.strip() or name in (".", "..") or Path(name).name != name:
        raise ValueError("Run name must be a single directory name")
    return config
