#!/usr/bin/env python3
"""CLI entry point for Phase 1 dataset generation.

Thin wrapper around :func:`deception_detection.data_gen.generate.main`. It
bootstraps ``src/`` onto ``sys.path`` so the script runs from a fresh checkout
without requiring ``pip install -e .`` first (though installing the package is
still the recommended path — see the README).

Examples:
    # Full run with the default config.
    python scripts/run_generation.py

    # Smoke test: one scenario, two samples per condition, verbose.
    python scripts/run_generation.py --scenario-id email_exfil_01 \\
        --num-generations 2 --log-level DEBUG

    # Only the data-exfiltration category.
    python scripts/run_generation.py --category data_exfiltration
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the src-layout package importable when running this file directly.
_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from deception_detection.data_gen.generate import main  # noqa: E402  (after path setup)

if __name__ == "__main__":
    main()
