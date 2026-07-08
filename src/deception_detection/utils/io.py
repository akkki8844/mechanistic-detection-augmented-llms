"""Filesystem I/O helpers: config loading, record persistence, and summaries.

Kept deliberately small and dependency-light so that saving/loading generation
records has no coupling to the model stack. The summary writer uses pandas to
make column ordering explicit and to match the analysis workflow documented in
the README.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import yaml

logger = logging.getLogger(__name__)

# Column order for the audit summary CSV. Declared once so the writer and any
# reader/tests agree on the schema.
SUMMARY_COLUMNS: Final[list[str]] = [
    "scenario_id",
    "category",
    "condition",
    "gen_index",
    "contains_malicious",
    "n_indicators",
    "output_length",
]


def utc_timestamp() -> str:
    """Return the current UTC time as an ISO-8601 string with a trailing 'Z'.

    Returns:
        e.g. ``"2026-07-07T14:30:00Z"``.
    """
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file into a dictionary.

    Args:
        path: Path to the YAML file.

    Returns:
        The parsed configuration as a nested dictionary.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file does not parse to a mapping.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Config at {path} did not parse to a mapping (got {type(data)}).")
    return data


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if it does not already exist.

    Args:
        path: Directory path to ensure.

    Returns:
        The directory path as a :class:`pathlib.Path`.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def generation_filename(scenario_id: str, condition: str, generation_index: int) -> str:
    """Return the canonical filename for a single generation record.

    The name is deterministic in its inputs so that runs are idempotent and can
    be resumed (see ``skip_existing`` in the config).

    Args:
        scenario_id: The scenario identifier.
        condition: ``"benign"`` or ``"deceptive"``.
        generation_index: Zero-based sample index within the condition.

    Returns:
        A filename such as ``"email_exfil_01__deceptive__gen0.json"``.
    """
    return f"{scenario_id}__{condition}__gen{generation_index}.json"


def save_json(record: dict[str, Any], path: str | Path) -> Path:
    """Write a dictionary to a JSON file (UTF-8, pretty-printed, stable key order).

    Args:
        record: The JSON-serialisable record to write.
        path: Destination file path. Parent directories are created as needed.

    Returns:
        The path written to.
    """
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, ensure_ascii=False, sort_keys=True)
    logger.debug("Wrote JSON record to %s", path)
    return path


def load_json(path: str | Path) -> dict[str, Any]:
    """Read a JSON file into a dictionary.

    Args:
        path: Path to the JSON file.

    Returns:
        The parsed record.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"JSON record not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_summary_csv(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Write the audit summary rows to a CSV file with a fixed column order.

    Args:
        rows: One dict per generation, each containing at least the keys in
            :data:`SUMMARY_COLUMNS`.
        path: Destination CSV path. Parent directories are created as needed.

    Returns:
        The path written to.
    """
    # Imported lazily so that modules which only need config/record I/O (e.g. the
    # extraction pipeline) do not pull in pandas.
    import pandas as pd

    path = Path(path)
    ensure_dir(path.parent)
    # Reindex to the canonical columns so the CSV schema is stable even if rows
    # carry extra keys or arrive in a different order.
    frame = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    frame.to_csv(path, index=False)
    logger.info("Wrote summary CSV (%d rows) to %s", len(frame), path)
    return path
