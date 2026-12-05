import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def manifest():
    return json.loads((ROOT / "configs/models.lock.json").read_text())


def model_path(name: str, data_dir: Path) -> Path:
    spec = manifest()[name]
    return data_dir / "models" / name / spec["revision"]


def require_model(name: str, data_dir: Path) -> Path:
    path = model_path(name, data_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"Missing {name} assets. Run scripts.download --component {name}")
    return path
