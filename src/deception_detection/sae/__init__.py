"""Phase 3: Sparse Autoencoder (SAE) training over residual-stream activations.

The SAE learns an over-complete, sparse dictionary of features from the Phase 2
activations, so that (Phase 4) a monosemantic "deception" feature can be
isolated and (Phase 5) causally tested with activation patching.

The pure helpers here — manifest parsing, file grouping, generation
de-duplication, dictionary sizing, and the L1 warmup schedule — carry no
``torch`` dependency and are unit-tested without it. Everything that touches
tensors (the :class:`~deception_detection.sae.model.SparseAutoencoder`, the
activation loader, and the training loop) imports ``torch`` lazily, matching the
Phase 1/2 convention that the repo stays importable and testable on a CPU-only
box with no model stack installed.
"""

from __future__ import annotations

from deception_detection.sae.data import (
    dedupe_generations,
    dict_size_for,
    l1_coefficient_at_step,
    meta_filename_for_activation,
    split_metas_by_condition,
)

__all__ = [
    "dedupe_generations",
    "dict_size_for",
    "l1_coefficient_at_step",
    "meta_filename_for_activation",
    "split_metas_by_condition",
]
