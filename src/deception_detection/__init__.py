"""Mechanistic detection of deceptive planning in tool-augmented LLMs.

This package accompanies the paper *Pre-empting Agentic Misalignment:
Mechanistic Detection of Deceptive Planning in Tool-Augmented LLMs*.

The public pipeline is staged; this module currently exposes only the Phase 1
(dataset-generation) building blocks. Later phases (activation extraction, SAE
training, feature analysis, activation patching) are intentionally absent.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
