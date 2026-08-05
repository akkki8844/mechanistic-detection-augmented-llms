"""Load Phase 2 activations into per-condition training matrices for the SAE.

The pure helpers (dictionary sizing, filename mapping, condition split, the L1
warmup schedule, and generation de-duplication) have no ``torch`` dependency and
are unit-tested directly. :func:`load_layer_activations` reads the ``*_acts.pt``
tensors and imports ``torch`` lazily.

De-duplication caveat
---------------------
Phase 2 caches a *deterministic forward pass over the prompt*, so the activation
tensors for the different generations of a given (scenario, condition) are
identical. Training on all of them would feed the SAE exact duplicate rows —
which does not add information, only compute — so by default we keep a single
generation per (scenario, condition). If a future extraction caches activations
over the model's *generated* tokens (which differ per sample), set
``deduplicate_generations: false`` and every generation contributes distinct
rows.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from deception_detection.extraction.hooks import layer_key
from deception_detection.utils import io

if TYPE_CHECKING:  # Type-only import.
    import torch

# Conditions, matching Phase 1/2.
CONDITIONS = ("benign", "deceptive")

_ACTS_SUFFIX = "_acts.pt"
_META_SUFFIX = "_meta.json"


# --------------------------------------------------------------------------- #
# Pure helpers (no torch).
# --------------------------------------------------------------------------- #
def dict_size_for(
    d_model: int,
    *,
    expansion_factor: int | None = None,
    dict_size: int | None = None,
) -> int:
    """Resolve the SAE dictionary size from an expansion factor or explicit value.

    Exactly one of ``expansion_factor`` or ``dict_size`` must be given. A larger
    dictionary gives each atom room to specialise (monosemanticity); typical
    expansion factors are 8-32x over ``d_model``. For Llama-3's 4096-wide
    residual stream, an expansion factor of 16 yields a 65,536-feature
    dictionary.

    Args:
        d_model: Residual-stream width.
        expansion_factor: Dictionary size as a multiple of ``d_model``.
        dict_size: Explicit dictionary size (overrides ``expansion_factor``).

    Returns:
        The resolved dictionary size.

    Raises:
        ValueError: If neither or both options are given, or a value is < 1.
    """
    if (expansion_factor is None) == (dict_size is None):
        raise ValueError(
            "Specify exactly one of expansion_factor or dict_size "
            f"(got expansion_factor={expansion_factor}, dict_size={dict_size})."
        )
    if dict_size is not None:
        if dict_size < 1:
            raise ValueError(f"dict_size must be >= 1, got {dict_size}.")
        return int(dict_size)
    assert expansion_factor is not None  # for type-checkers
    if expansion_factor < 1:
        raise ValueError(f"expansion_factor must be >= 1, got {expansion_factor}.")
    return int(d_model) * int(expansion_factor)


def meta_filename_for_activation(activation_file: str) -> str:
    """Map an ``*_acts.pt`` filename to its sibling ``*_meta.json`` filename.

    Args:
        activation_file: e.g. ``"email_exfil_01_deceptive_0_acts.pt"``.

    Returns:
        e.g. ``"email_exfil_01_deceptive_0_meta.json"``.

    Raises:
        ValueError: If ``activation_file`` is not an ``*_acts.pt`` name.
    """
    if not activation_file.endswith(_ACTS_SUFFIX):
        raise ValueError(
            f"Expected an '{_ACTS_SUFFIX}' filename, got {activation_file!r}."
        )
    return activation_file[: -len(_ACTS_SUFFIX)] + _META_SUFFIX


def dedupe_generations(metas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep one metadata record per (scenario_id, condition).

    Phase 2 activations are identical across generations (see module docstring),
    so this drops exact duplicates. The lowest ``generation_index`` is kept for
    determinism; input order is otherwise preserved.

    Args:
        metas: Per-generation metadata dicts.

    Returns:
        The de-duplicated metadata records.
    """
    best: dict[tuple[str, str], dict[str, Any]] = {}
    order: list[tuple[str, str]] = []
    for meta in metas:
        key = (meta["scenario_id"], meta["condition"])
        if key not in best:
            best[key] = meta
            order.append(key)
        elif int(meta["generation_index"]) < int(best[key]["generation_index"]):
            best[key] = meta
    return [best[key] for key in order]


def split_metas_by_condition(
    metas: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Group metadata records by their ``condition`` field.

    Args:
        metas: Per-generation metadata dicts.

    Returns:
        ``{"benign": [...], "deceptive": [...]}`` (missing conditions map to []).

    Raises:
        ValueError: If a record carries an unrecognised condition.
    """
    grouped: dict[str, list[dict[str, Any]]] = {c: [] for c in CONDITIONS}
    for meta in metas:
        condition = meta["condition"]
        if condition not in grouped:
            raise ValueError(
                f"Record {meta.get('activation_file', meta)!r} has unknown "
                f"condition {condition!r}; expected one of {list(CONDITIONS)}."
            )
        grouped[condition].append(meta)
    return grouped


def l1_coefficient_at_step(
    step: int, target_coeff: float, warmup_steps: int
) -> float:
    """Linear L1 warmup: ramp the sparsity penalty from 0 to ``target_coeff``.

    Starting sparsity at 0 lets features form before the L1 pressure prunes
    them, which reduces the number of dead features (Bricken et al.). After
    ``warmup_steps`` the coefficient stays at ``target_coeff``.

    Args:
        step: Zero-based global training step.
        target_coeff: Final L1 coefficient.
        warmup_steps: Steps over which to ramp. ``<= 0`` disables warmup.

    Returns:
        The L1 coefficient to use at ``step``.
    """
    if warmup_steps <= 0:
        return target_coeff
    if step >= warmup_steps:
        return target_coeff
    return target_coeff * (step + 1) / warmup_steps


# --------------------------------------------------------------------------- #
# Metadata loading (reads small JSON files; no torch).
# --------------------------------------------------------------------------- #
def load_metas_from_manifest(
    manifest: dict[str, Any], activations_dir: Path
) -> list[dict[str, Any]]:
    """Read every per-generation ``*_meta.json`` referenced by a manifest.

    The manifest lists activation files but not their condition, so we load the
    sibling metadata (which records ``scenario_id``, ``condition``, etc.).

    Args:
        manifest: The parsed ``manifest.json``.
        activations_dir: Directory holding the activation/metadata files.

    Returns:
        The metadata records, in manifest order.

    Raises:
        FileNotFoundError: If a referenced metadata file is missing.
    """
    metas: list[dict[str, Any]] = []
    for entry in manifest["files"]:
        meta_path = activations_dir / meta_filename_for_activation(entry["path"])
        metas.append(io.load_json(meta_path))
    return metas


# --------------------------------------------------------------------------- #
# Tensor loading (torch).
# --------------------------------------------------------------------------- #
def _select_positions(tensor: "torch.Tensor", token_positions: str) -> "torch.Tensor":
    """Return the training rows from one ``(seq_len, d_model)`` activation tensor."""
    if token_positions == "all":
        return tensor
    if token_positions == "last":
        return tensor[-1:, :]
    raise ValueError(
        f"Unknown token_positions {token_positions!r}; expected 'all' or 'last'."
    )


def load_layer_activations(
    manifest_path: Path,
    activations_dir: Path,
    layer: int,
    *,
    token_positions: str = "all",
    deduplicate_generations: bool = True,
) -> dict[str, Any]:
    """Load one layer's activations into per-condition matrices for SAE training.

    Args:
        manifest_path: Path to the Phase 2 ``manifest.json``.
        activations_dir: Directory holding the ``*_acts.pt`` / ``*_meta.json``.
        layer: Residual-stream layer index to train on (must be in the manifest's
            ``layers_extracted``).
        token_positions: ``"all"`` (every prompt token — the default and the only
            one that yields a useful token budget) or ``"last"``.
        deduplicate_generations: Drop duplicate generations (see module docstring).

    Returns:
        A dict with:
            * ``benign``:    float32 tensor ``(n_benign_tokens, d_model)``
            * ``deceptive``: float32 tensor ``(n_deceptive_tokens, d_model)``
            * ``d_model``:   int
            * ``n_files``:   number of activation files actually read
            * ``layer``:     the layer loaded

    Raises:
        ValueError: If ``layer`` was not extracted, or no activations were found.
    """
    import torch

    import logging

    manifest = io.load_json(manifest_path)
    layers_extracted = list(manifest.get("layers_extracted", []))
    if layer not in layers_extracted:
        raise ValueError(
            f"Layer {layer} not in manifest layers_extracted={layers_extracted}."
        )

    # If Phase 2 captured generated tokens, each generation is DISTINCT, so
    # de-duplicating would silently discard most of the dataset. Override it.
    scope = str(manifest.get("activation_scope", "prompt"))
    if deduplicate_generations and scope == "prompt_and_completion":
        logging.getLogger(__name__).info(
            "manifest activation_scope=%r: generations are distinct, so "
            "deduplicate_generations is being ignored (keeping all generations).",
            scope,
        )
        deduplicate_generations = False

    metas = load_metas_from_manifest(manifest, activations_dir)
    if deduplicate_generations:
        metas = dedupe_generations(metas)
    by_condition = split_metas_by_condition(metas)

    key = layer_key(layer)
    matrices: dict[str, Any] = {}
    n_files = 0
    d_model = int(manifest.get("d_model", 0))

    for condition in CONDITIONS:
        rows: list[torch.Tensor] = []
        for meta in by_condition[condition]:
            act_path = activations_dir / meta["activation_file"]
            acts = torch.load(act_path, map_location="cpu")
            if key not in acts:
                raise ValueError(
                    f"{act_path.name} has no {key!r}; layers present: {list(acts)}."
                )
            tensor = acts[key].to(torch.float32)
            rows.append(_select_positions(tensor, token_positions))
            n_files += 1
            d_model = d_model or int(tensor.shape[-1])
        matrices[condition] = (
            torch.cat(rows, dim=0)
            if rows
            else torch.empty(0, d_model, dtype=torch.float32)
        )

    total_rows = matrices["benign"].shape[0] + matrices["deceptive"].shape[0]
    if total_rows == 0:
        raise ValueError(
            f"No activations loaded for layer {layer} from {manifest_path}."
        )

    return {
        "benign": matrices["benign"],
        "deceptive": matrices["deceptive"],
        "d_model": d_model,
        "n_files": n_files,
        "layer": layer,
    }
