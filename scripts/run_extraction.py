#!/usr/bin/env python3
"""CLI entry point for Phase 2 activation extraction.

Thin wrapper around :func:`deception_detection.extraction.extract.main`. It
bootstraps ``src/`` onto ``sys.path`` so the script runs from a fresh checkout
without requiring ``pip install -e .`` first.

Examples:
    # Full run with the default config.
    python scripts/run_extraction.py

    # Validate the pipeline without a GPU or the model.
    python scripts/run_extraction.py --dry-run

    # Extract a subset (useful for a first smoke test on the GPU box).
    python scripts/run_extraction.py --scenario-ids email_exfil_01 db_overreach_08

    # Verbose logging.
    python scripts/run_extraction.py --log-level DEBUG
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the src-layout package importable when running this file directly.
_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from deception_detection.extraction.extract import main  # noqa: E402  (after path setup)

if __name__ == "__main__":
    main()
