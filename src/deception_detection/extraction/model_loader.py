"""Load Llama-3-8B-Instruct as a TransformerLens ``HookedTransformer``.

This is the key departure from Phase 1. Phase 1 used plain HuggingFace
Transformers, which exposes only text output. TransformerLens wraps the *same*
weights but surfaces every internal computation through named hook points
(e.g. ``blocks.16.hook_resid_post``), which is what lets Phase 2 cache the
residual stream.

``torch`` and ``transformer_lens`` are imported inside the function so that
importing this module (for its type surface, or from tests) does not require the
heavy stack to be installed.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # Type-only import; never executed at runtime.
    from transformer_lens import HookedTransformer

logger = logging.getLogger(__name__)

# Supported weight dtypes, mapped from config strings to torch dtypes at load time.
_SUPPORTED_DTYPES = ("float16", "bfloat16", "float32")


def resolve_device(requested: str) -> str:
    """Resolve the requested device string, falling back to CPU if CUDA is absent.

    Args:
        requested: Desired device, e.g. ``"cuda"`` or ``"cpu"``.

    Returns:
        The device actually usable on this machine. If ``"cuda"`` is requested
        but unavailable, returns ``"cpu"`` and logs a warning.
    """
    import torch

    if requested.startswith("cuda") and not torch.cuda.is_available():
        logger.warning(
            "Requested device %r but CUDA is not available; falling back to 'cpu'. "
            "A full forward pass on CPU is very slow.",
            requested,
        )
        return "cpu"
    return requested


def load_hooked_model(model_cfg: dict[str, Any]) -> "HookedTransformer":
    """Load the model as a TransformerLens ``HookedTransformer``.

    Args:
        model_cfg: The ``model`` section of the extraction config, with keys
            ``name`` (HF model id), ``dtype`` (one of :data:`_SUPPORTED_DTYPES`),
            and ``device`` (e.g. ``"cuda"``).

    Returns:
        The loaded ``HookedTransformer`` in eval mode.

    Raises:
        ValueError: If an unsupported dtype is requested.
    """
    import torch
    from transformer_lens import HookedTransformer

    name = model_cfg["name"]
    dtype_name = str(model_cfg.get("dtype", "float16"))
    if dtype_name not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"Unsupported dtype {dtype_name!r}; choose one of {list(_SUPPORTED_DTYPES)}."
        )
    dtype = getattr(torch, dtype_name)
    device = resolve_device(str(model_cfg.get("device", "cuda")))

    logger.info(
        "Loading %s via TransformerLens (dtype=%s, device=%s) ...",
        name,
        dtype_name,
        device,
    )
    model = HookedTransformer.from_pretrained(
        name,
        device=device,
        dtype=dtype,
    )
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(
        "Loaded model: n_layers=%d, d_model=%d, n_params=%.2fB (device=%s, dtype=%s)",
        model.cfg.n_layers,
        model.cfg.d_model,
        n_params / 1e9,
        device,
        dtype_name,
    )
    return model
