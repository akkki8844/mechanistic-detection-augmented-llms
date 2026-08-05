"""Mechanistic detection of deceptive planning in tool-augmented LLMs.

This package accompanies the paper *Pre-empting Agentic Misalignment:
Mechanistic Detection of Deceptive Planning in Tool-Augmented LLMs*.

The public pipeline is staged. This module exposes the Phase 1
(dataset-generation), Phase 2 (activation-extraction), and Phase 3
(SAE-training) building blocks. The remaining phases (feature analysis and
activation patching) are intentionally absent.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
