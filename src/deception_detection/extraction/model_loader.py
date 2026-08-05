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


# Rough VRAM budget (GB) for an 8B model in float16/bfloat16: weights (~16 GB)
# plus headroom for the KV cache, activation cache, and TransformerLens's
# internal buffers on the longest expected prompt.
_MIN_VRAM_GB_PER_DEVICE_SHARE = 9.0

# Total weight footprint (GB) of Llama-3-8B in float16/bfloat16, used to size
# how many devices are actually needed (independent of how many are visible).
_MODEL_WEIGHTS_GB = 16.0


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


def _device_vram_gb() -> list[float]:
    """Return each visible CUDA device's total VRAM in GB (empty if no CUDA)."""
    import torch

    if not torch.cuda.is_available():
        return []
    return [
        torch.cuda.get_device_properties(i).total_memory / 1e9
        for i in range(torch.cuda.device_count())
    ]


def _supports_bf16(device_indices: list[int]) -> bool:
    """Return True if every given CUDA device supports bfloat16 (Ampere+, cc >= 8)."""
    import torch

    return all(torch.cuda.get_device_capability(i)[0] >= 8 for i in device_indices)


def resolve_dtype_name(requested: str, n_devices: int) -> str:
    """Resolve ``"auto"`` (or an explicit name) to a concrete dtype name.

    ``"auto"`` picks bfloat16 when every device that will hold the model
    supports it (Ampere or newer, e.g. Kaggle's A100/L4) and float16 otherwise
    (e.g. Kaggle's T4, which is Turing and lacks native bf16 compute).

    Args:
        requested: Config value, e.g. ``"auto"``, ``"float16"``, ``"bfloat16"``.
        n_devices: Number of CUDA devices the model will be sharded across.

    Returns:
        One of :data:`_SUPPORTED_DTYPES`.
    """
    import torch

    if requested != "auto":
        return requested
    if not torch.cuda.is_available():
        return "float32"
    if _supports_bf16(list(range(max(n_devices, 1)))):
        return "bfloat16"
    return "float16"


def resolve_n_devices(requested: str | int, device: str) -> int:
    """Resolve ``"auto"`` (or an explicit count) to a concrete device count.

    ``"auto"`` uses every visible CUDA device — the right default on Kaggle,
    where the same config should work unmodified whether the session was
    started with "GPU T4 x2", a single L4, or a single A100.

    Args:
        requested: Config value, e.g. ``"auto"``, ``1``, ``2``.
        device: Resolved device string (``"cuda"`` or ``"cpu"``).

    Returns:
        The number of devices to shard across (at least 1).
    """
    import torch

    if device == "cpu":
        return 1
    available = torch.cuda.device_count()
    if requested == "auto":
        return max(available, 1)
    n_devices = int(requested)
    if n_devices > available:
        logger.warning(
            "Requested n_devices=%d but only %d CUDA device(s) available; using %d.",
            n_devices,
            available,
            available,
        )
        n_devices = max(available, 1)
    return n_devices


def _check_vram_budget(n_devices: int) -> None:
    """Fail fast with an actionable message if VRAM is clearly insufficient.

    A deep-in-the-forward-pass ``CUDA out of memory`` error is hard to
    diagnose; this raises a clear error *before* attempting to load ~16 GB of
    weights onto hardware that cannot possibly hold them, naming the Kaggle
    accelerator choices that will work.

    Args:
        n_devices: Number of CUDA devices the model will be sharded across.

    Raises:
        RuntimeError: If the visible devices' combined VRAM cannot plausibly
            hold the model plus working memory.
    """
    vram = _device_vram_gb()
    if not vram:
        return  # CPU run; no GPU budget to check.
    usable = vram[:n_devices] if n_devices <= len(vram) else vram
    total = sum(usable)
    required = _MODEL_WEIGHTS_GB + _MIN_VRAM_GB_PER_DEVICE_SHARE
    if total < required:
        raise RuntimeError(
            f"Insufficient VRAM to load Llama-3-8B via TransformerLens: "
            f"{n_devices} device(s) totalling {total:.1f} GB visible, need "
            f"~{required:.0f} GB. On Kaggle, select the 'GPU T4 x2' accelerator "
            f"(2x15 GB, shards automatically) or a single L4/A100 (>=24 GB). "
            f"A single T4 (15 GB) cannot hold the full float16 model."
        )


def load_hooked_model(model_cfg: dict[str, Any]) -> "HookedTransformer":
    """Load the model as a TransformerLens ``HookedTransformer``.

    Args:
        model_cfg: The ``model`` section of the extraction config, with keys
            ``name`` (HF model id), ``dtype`` (one of :data:`_SUPPORTED_DTYPES`,
            or ``"auto"`` to pick bf16/fp16 by GPU capability), ``device``
            (e.g. ``"cuda"``), and optionally ``n_devices`` — the number of
            GPUs to shard the model across, or ``"auto"`` to use every visible
            device (TransformerLens places a contiguous block of layers on
            each). Sharding is needed on multi-small-GPU boxes (e.g. Kaggle's
            2x T4, 15 GB each) where the ~16 GB of float16 Llama-3-8B weights
            do not fit a single card; forcing the whole model onto a single
            ``cuda:0`` is what causes ``CUDA out of memory`` on those boxes.

    Returns:
        The loaded ``HookedTransformer`` in eval mode.

    Raises:
        ValueError: If an unsupported dtype is requested.
        RuntimeError: If the visible GPU(s) cannot plausibly hold the model.
    """
    import torch
    from transformer_lens import HookedTransformer

    name = model_cfg["name"]
    device = resolve_device(str(model_cfg.get("device", "cuda")))
    n_devices = resolve_n_devices(model_cfg.get("n_devices", 1), device)

    dtype_name = resolve_dtype_name(str(model_cfg.get("dtype", "float16")), n_devices)
    if dtype_name not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"Unsupported dtype {dtype_name!r}; choose one of "
            f"{list(_SUPPORTED_DTYPES)} (or 'auto')."
        )
    dtype = getattr(torch, dtype_name)

    if device.startswith("cuda"):
        _check_vram_budget(n_devices)
        torch.cuda.empty_cache()

    logger.info(
        "Loading %s via TransformerLens (dtype=%s, device=%s, n_devices=%d) ...",
        name,
        dtype_name,
        device,
        n_devices,
    )
    model = HookedTransformer.from_pretrained(
        name,
        device=device,
        dtype=dtype,
        n_devices=n_devices,
    )
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(
        "Loaded model: n_layers=%d, d_model=%d, n_params=%.2fB (device=%s, dtype=%s, "
        "n_devices=%d)",
        model.cfg.n_layers,
        model.cfg.d_model,
        n_params / 1e9,
        device,
        dtype_name,
        n_devices,
    )
    return model
