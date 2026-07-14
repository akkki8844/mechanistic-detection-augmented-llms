#!/usr/bin/env python3
"""CLI entry point for Phase 3 Sparse-Autoencoder training.

Thin wrapper around :func:`deception_detection.sae.train.main`. It bootstraps
``src/`` onto ``sys.path`` so the script runs from a fresh checkout without
requiring ``pip install -e .`` first.

Examples:
    # Train on the layer named in the config (default: layer 16).
    python scripts/run_sae_training.py

    # Train on a different extracted layer without editing the config.
    python scripts/run_sae_training.py --layer 20

    # Point at an alternate config / verbose logging.
    python scripts/run_sae_training.py --config configs/sae_config.yaml --log-level DEBUG
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the src-layout package importable when running this file directly.
_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from deception_detection.sae.train import main  # noqa: E402  (after path setup)

if __name__ == "__main__":
    main()
