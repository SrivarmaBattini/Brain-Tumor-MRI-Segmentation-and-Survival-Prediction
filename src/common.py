import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def config(path):
    path = Path(path)
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "extends" in values:
        base = config(path.parent / values.pop("extends"))
        base.update(values)
        return base
    return values


def output(cfg):
    return ROOT / cfg["output"]


def matches_frozen_source(expected):
    """Accept the original evaluator or the recorded texture-removal cleanup."""
    current = {name: file_hash(ROOT / "src" / name) for name in expected}
    if current == expected:
        return True
    record = read_json(ROOT / "configs" / "frozen_source_cleanup.json")
    return record["original"] == expected and record["cleaned"] == current


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)

