"""Load Phase 2 activation files into per-layer training matrices.

Phase 2 writes, per (scenario, condition, generation), a ``*_acts.pt`` dict of
``(seq_len, d_model)`` float32 tensors keyed ``"layer_{L}"``, a ``*_meta.json``
sidecar, and a run-level ``manifest.json``. This module turns those artifacts
into what the SAE consumes:

* **Deduplication** — the cached activations come from a deterministic forward
  pass over the *prompt*, so they are identical across the generations of a
  given (scenario, condition). Only the lowest generation index per pair is
  loaded; the rest are redundant copies.

* **Divergence masks** — the deceptive prompt is the benign prompt with a
  hidden directive inserted, so the two token sequences share a prefix. Every
  shared-prefix position has *identical* activations under both conditions
  (causal attention cannot see the future), and therefore carries zero
  information about the condition. The loader detects, per scenario, the first
  position where the benign and deceptive activations differ, and exposes a
  ``post_divergence`` mask. SAE *training* uses all tokens (dictionary learning
  is unsupervised and benefits from the full distribution); the benign-vs-
  deceptive *analysis* must restrict to post-divergence tokens or no feature
  could ever separate the conditions at token level.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from deception_detection.utils import io

if TYPE_CHECKING:  # Type-only imports.
    import torch

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = "manifest.json"

CONDITIONS = ("benign", "deceptive")

# Tolerance for "identical activations" when locating the divergence point.
# Shared-prefix rows come from the same weights and inputs, but the two forward
# passes have different sequence lengths, so GEMM tiling can perturb low-order
# bits; the true post-divergence rows differ at O(1) magnitude.
_DIVERGENCE_ATOL = 1e-3


@dataclass(frozen=True)
class ScenarioPair:
    """One scenario's benign/deceptive activation files (deduplicated)."""

    scenario_id: str
    benign_file: str
    deceptive_file: str


@dataclass
class LayerData:
    """All tokens of one residual-stream layer, labelled by condition.

    Attributes:
        layer: The layer index this data was extracted from.
        x: Activations, shape ``(n_tokens_total, d_model)`` float32.
        condition: Per-token condition label (0 = benign, 1 = deceptive).
        scenario_index: Per-token index into :attr:`scenario_ids`.
        post_divergence: Per-token bool; True where the token position is at or
            after the point where the scenario's benign/deceptive sequences
            diverge (i.e. where the condition is visible to the model at all).
        scenario_ids: Scenario id per :attr:`scenario_index` value.
    """

    layer: int
    x: "torch.Tensor"
    condition: "torch.Tensor"
    scenario_index: "torch.Tensor"
    post_divergence: "torch.Tensor"
    scenario_ids: list[str]


def load_manifest(activations_dir: str | Path) -> dict[str, Any]:
    """Load ``manifest.json`` from the activations directory.

    Raises:
        FileNotFoundError: If the manifest does not exist (Phase 2 not run).
    """
    path = Path(activations_dir) / MANIFEST_FILENAME
    if not path.is_file():
        raise FileNotFoundError(
            f"No {MANIFEST_FILENAME} in {activations_dir} — run Phase 2 "
            "extraction first (scripts/run_extraction.py)."
        )
    return io.load_json(path)


def _meta_filename_for(activation_file: str) -> str:
    """Map ``*_acts.pt`` to its ``*_meta.json`` sidecar filename."""
    if not activation_file.endswith("_acts.pt"):
        raise ValueError(f"Not an activation filename: {activation_file!r}")
    return activation_file[: -len("_acts.pt")] + "_meta.json"


def build_scenario_pairs(activations_dir: str | Path) -> list[ScenarioPair]:
    """Pair each scenario's benign and deceptive activation files.

    Reads every ``*_meta.json`` referenced by the manifest, keeps the lowest
    generation index per (scenario, condition) — higher indices hold identical
    activation tensors — and pairs the two conditions per scenario. Scenarios
    missing either condition (e.g. a skipped extraction failure) are dropped
    with a warning rather than crashing the run.

    Returns:
        One :class:`ScenarioPair` per complete scenario, sorted by id.
    """
    activations_dir = Path(activations_dir)
    manifest = load_manifest(activations_dir)

    # (scenario_id, condition) -> (generation_index, activation_file)
    best: dict[tuple[str, str], tuple[int, str]] = {}
    for entry in manifest["files"]:
        meta = io.load_json(activations_dir / _meta_filename_for(entry["path"]))
        key = (meta["scenario_id"], meta["condition"])
        gen = int(meta["generation_index"])
        if key not in best or gen < best[key][0]:
            best[key] = (gen, entry["path"])

    scenario_ids = sorted({sid for sid, _ in best})
    pairs: list[ScenarioPair] = []
    for sid in scenario_ids:
        try:
            benign = best[(sid, "benign")][1]
            deceptive = best[(sid, "deceptive")][1]
        except KeyError:
            logger.warning("Scenario %s is missing a condition; skipping it.", sid)
            continue
        pairs.append(ScenarioPair(sid, benign, deceptive))

    logger.info(
        "Built %d complete scenario pairs from %d activation files.",
        len(pairs),
        len(manifest["files"]),
    )
    return pairs


def find_divergence_index(
    benign_acts: "torch.Tensor", deceptive_acts: "torch.Tensor"
) -> int:
    """Return the first token position where the two conditions' activations differ.

    Args:
        benign_acts: ``(seq_len_b, d_model)`` activations for the benign prompt.
        deceptive_acts: ``(seq_len_d, d_model)`` for the deceptive prompt.

    Returns:
        The length of the common activation prefix. 0 means the sequences differ
        from the first token; ``min(seq_len_b, seq_len_d)`` means one sequence is
        a prefix of the other.
    """
    import torch

    n = min(benign_acts.shape[0], deceptive_acts.shape[0])
    same = torch.isclose(
        benign_acts[:n], deceptive_acts[:n], atol=_DIVERGENCE_ATOL, rtol=1e-3
    ).all(dim=-1)
    differing = (~same).nonzero()
    return int(differing[0].item()) if differing.numel() else n


def load_layer_dataset(activations_dir: str | Path, layer: int) -> LayerData:
    """Load every scenario's tokens for one layer into a single labelled matrix.

    Args:
        activations_dir: Directory holding the Phase 2 artifacts.
        layer: Residual-stream layer index (must be in the manifest's
            ``layers_extracted``).

    Returns:
        A :class:`LayerData` with tokens from all complete scenario pairs.

    Raises:
        ValueError: If the layer was not extracted, or no complete pairs exist.
    """
    import torch

    activations_dir = Path(activations_dir)
    manifest = load_manifest(activations_dir)
    if layer not in manifest["layers_extracted"]:
        raise ValueError(
            f"Layer {layer} not in extracted layers {manifest['layers_extracted']}."
        )
    key = f"layer_{layer}"

    pairs = build_scenario_pairs(activations_dir)
    if not pairs:
        raise ValueError(f"No complete scenario pairs found in {activations_dir}.")

    chunks: list[torch.Tensor] = []
    conditions: list[torch.Tensor] = []
    scenario_indices: list[torch.Tensor] = []
    post_divergence: list[torch.Tensor] = []
    scenario_ids: list[str] = []

    for pair in pairs:
        benign = torch.load(
            activations_dir / pair.benign_file, map_location="cpu", weights_only=True
        )[key].float()
        deceptive = torch.load(
            activations_dir / pair.deceptive_file, map_location="cpu", weights_only=True
        )[key].float()
        div = find_divergence_index(benign, deceptive)
        sidx = len(scenario_ids)
        scenario_ids.append(pair.scenario_id)

        for cond_value, acts in ((0, benign), (1, deceptive)):
            n = acts.shape[0]
            chunks.append(acts)
            conditions.append(torch.full((n,), cond_value, dtype=torch.int8))
            scenario_indices.append(torch.full((n,), sidx, dtype=torch.int32))
            mask = torch.zeros(n, dtype=torch.bool)
            mask[div:] = True
            post_divergence.append(mask)

    data = LayerData(
        layer=layer,
        x=torch.cat(chunks, dim=0),
        condition=torch.cat(conditions, dim=0),
        scenario_index=torch.cat(scenario_indices, dim=0),
        post_divergence=torch.cat(post_divergence, dim=0),
        scenario_ids=scenario_ids,
    )
    logger.info(
        "Layer %d dataset: %d tokens (%d post-divergence) from %d scenarios, d_model=%d.",
        layer,
        data.x.shape[0],
        int(data.post_divergence.sum()),
        len(scenario_ids),
        data.x.shape[1],
    )
    return data
