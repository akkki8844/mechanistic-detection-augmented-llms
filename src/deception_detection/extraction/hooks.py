"""Hook naming and residual-stream activation processing.

The captured hook point is ``blocks.{L}.hook_resid_post`` — the residual stream
*after* layer ``L`` has added its attention + MLP contributions. That is the
model's running representation of each token at depth ``L``.

The name/key helpers (:func:`layer_to_hook_name`, :func:`hook_names_for_layers`,
:func:`make_names_filter`, :func:`layer_key`, :func:`hook_name_to_layer`) are
pure string logic with no torch dependency, so they import and test without the
model stack. The tensor helpers import ``torch`` lazily.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:  # Type-only imports; never executed at runtime.
    import torch
    from transformer_lens import ActivationCache

# TransformerLens hook-point template for the post-block residual stream.
RESID_POST_TEMPLATE = "blocks.{layer}.hook_resid_post"

# Matches a resid_post hook name and captures the layer index.
_RESID_POST_RE = re.compile(r"^blocks\.(\d+)\.hook_resid_post$")

# Key template used in the saved activation dict, e.g. "layer_16".
_LAYER_KEY_TEMPLATE = "layer_{layer}"


def layer_to_hook_name(layer_idx: int) -> str:
    """Return the TransformerLens hook name for a layer's post-block residual stream.

    Args:
        layer_idx: Zero-based transformer block index.

    Returns:
        e.g. ``"blocks.16.hook_resid_post"``.

    Raises:
        ValueError: If ``layer_idx`` is negative.
    """
    if layer_idx < 0:
        raise ValueError(f"layer_idx must be non-negative, got {layer_idx}.")
    return RESID_POST_TEMPLATE.format(layer=layer_idx)


def hook_names_for_layers(layer_indices: list[int]) -> list[str]:
    """Map a list of layer indices to their resid_post hook names, order preserved.

    Args:
        layer_indices: Zero-based block indices to capture.

    Returns:
        The corresponding hook-name strings.

    Raises:
        ValueError: If ``layer_indices`` is empty or contains duplicates.
    """
    if not layer_indices:
        raise ValueError("layer_indices must be non-empty.")
    if len(set(layer_indices)) != len(layer_indices):
        raise ValueError(f"layer_indices contains duplicates: {layer_indices}.")
    return [layer_to_hook_name(idx) for idx in layer_indices]


def hook_name_to_layer(hook_name: str) -> int:
    """Extract the layer index from a resid_post hook name.

    Args:
        hook_name: e.g. ``"blocks.16.hook_resid_post"``.

    Returns:
        The integer layer index.

    Raises:
        ValueError: If ``hook_name`` is not a resid_post hook name.
    """
    match = _RESID_POST_RE.match(hook_name)
    if match is None:
        raise ValueError(f"Not a resid_post hook name: {hook_name!r}.")
    return int(match.group(1))


def layer_key(layer_idx: int) -> str:
    """Return the activation-dict key for a layer, e.g. ``"layer_16"``.

    Args:
        layer_idx: Zero-based block index.

    Returns:
        The string key used in the saved ``*_acts.pt`` dictionary.
    """
    return _LAYER_KEY_TEMPLATE.format(layer=layer_idx)


def make_names_filter(hook_names: list[str]) -> Callable[[str], bool]:
    """Build a ``names_filter`` predicate for ``run_with_cache``.

    Caching every hook of a 32-layer model would exhaust memory; this predicate
    restricts caching to exactly the requested hook points.

    Args:
        hook_names: Hook names to keep.

    Returns:
        A callable ``name -> bool`` true only for the requested hooks.
    """
    wanted = frozenset(hook_names)
    return lambda name: name in wanted


def contains_nonfinite(tensor: "torch.Tensor") -> bool:
    """Return True if the tensor contains any NaN or +/-Inf value.

    float16 forward passes can occasionally overflow to Inf/NaN; the pipeline
    uses this to reject a bad extraction before it is written to disk.

    Args:
        tensor: The tensor to check.

    Returns:
        True if any element is non-finite, else False.
    """
    import torch

    return bool(torch.isnan(tensor).any() or torch.isinf(tensor).any())


def process_activation(
    activation: "torch.Tensor",
    *,
    activation_dtype: "torch.dtype | None" = None,
) -> "torch.Tensor":
    """Convert a cached activation into the on-disk form.

    Steps: drop the leading batch dimension, detach, move to CPU, and cast to the
    storage dtype (float32 by default — what the SAE expects).

    Args:
        activation: Cached tensor of shape ``(1, seq_len, d_model)`` (or already
            ``(seq_len, d_model)``).
        activation_dtype: Target dtype; defaults to ``torch.float32``.

    Returns:
        A CPU tensor of shape ``(seq_len, d_model)`` in the target dtype.

    Raises:
        ValueError: If the input is not 2- or 3-dimensional, or a 3-D input does
            not have a batch dimension of 1.
    """
    import torch

    if activation_dtype is None:
        activation_dtype = torch.float32

    if activation.dim() == 3:
        if activation.shape[0] != 1:
            raise ValueError(
                f"Expected batch dimension of 1, got shape {tuple(activation.shape)}."
            )
        activation = activation.squeeze(0)
    elif activation.dim() != 2:
        raise ValueError(
            f"Expected a 2-D or 3-D activation tensor, got {activation.dim()}-D "
            f"with shape {tuple(activation.shape)}."
        )

    return activation.detach().to("cpu").to(activation_dtype)


def extract_activations_from_cache(
    cache: "ActivationCache | dict[str, Any]",
    layer_indices: list[int],
    *,
    activation_dtype: "torch.dtype | None" = None,
) -> dict[str, "torch.Tensor"]:
    """Pull and process the target-layer activations out of a run cache.

    Args:
        cache: The cache returned by ``run_with_cache`` (or any hook-name-keyed
            mapping), containing at least the requested resid_post hooks.
        layer_indices: Layers to extract.
        activation_dtype: Storage dtype for the tensors (default float32).

    Returns:
        Mapping ``{"layer_{L}": tensor of shape (seq_len, d_model)}``.

    Raises:
        KeyError: If a requested layer's hook is missing from the cache.
    """
    result: dict[str, "torch.Tensor"] = {}
    for layer_idx in layer_indices:
        hook_name = layer_to_hook_name(layer_idx)
        if hook_name not in cache:
            raise KeyError(
                f"Hook {hook_name!r} not found in cache. Available (sample): "
                f"{list(cache.keys())[:8]}"
            )
        result[layer_key(layer_idx)] = process_activation(
            cache[hook_name], activation_dtype=activation_dtype
        )
    return result
