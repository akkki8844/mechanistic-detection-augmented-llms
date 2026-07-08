"""Phase 2: residual-stream activation extraction via TransformerLens.

Public API re-exports the hook helpers and pipeline entry points. The heavy
model dependencies (``torch``, ``transformer_lens``) are imported lazily inside
the functions that need them, so this package — and the pure hook-naming and
metadata/manifest helpers — can be imported and unit-tested without a GPU or the
model weights.
"""

from __future__ import annotations

from deception_detection.extraction.hooks import (
    hook_name_to_layer,
    hook_names_for_layers,
    layer_key,
    layer_to_hook_name,
    make_names_filter,
)

__all__ = [
    "hook_name_to_layer",
    "hook_names_for_layers",
    "layer_key",
    "layer_to_hook_name",
    "make_names_filter",
]
