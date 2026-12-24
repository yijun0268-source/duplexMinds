"""Portable workspace paths and atomic telemetry on the shared DSW/DLC mount."""

import hashlib
import errno
import json
import os
from pathlib import Path
import time
import uuid

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "DuplexMinds"
OUTPUT = ROOT / "code/hf"


def path(value, write=False):
    """Restrict writes to the training workspace and existing code outputs."""
    candidate = Path(value)
    candidate = (ROOT / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
    boundaries = (WORK, ROOT / "code") if write else (ROOT,)
    if not any(candidate.is_relative_to(base) for base in boundaries):
        raise ValueError(f"Path escapes permitted directory: {value}")
    return candidate


def relative(value):
    return str(path(value).relative_to(ROOT))


def digest(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def sha(value):
    hasher = hashlib.sha256()
    with path(value).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def dump(value_path, value):
    """Publish JSON atomically, also when several threads use the same directory."""
    target = path(value_path, write=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def read(value_path):
    # Shared NFS can briefly retain the old inode after an atomic publication.
    # Retry only ESTALE; malformed JSON and real I/O failures stay visible.
    for attempt in range(5):
        try:
            return json.loads(path(value_path).read_text())
        except OSError as exc:
            if exc.errno != errno.ESTALE or attempt == 4:
                raise
            time.sleep(.05 * (attempt + 1))


def append(value_path, value):
    target = path(value_path, write=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()


def event(value_path, kind, **fields):
    append(value_path, {"event": kind, "time": time.time(), **fields})


def seed_for(seed, *parts):
    return int(digest([seed, *parts])[:8], 16)
