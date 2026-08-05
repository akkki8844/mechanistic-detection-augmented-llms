"""Phase 4 (first pass): benign-vs-deceptive statistics over learned SAE features.

All statistics are computed on **post-divergence tokens only** (see
:mod:`deception_detection.sae.data`): positions before the benign/deceptive
prompts diverge have bitwise-identical activations under both conditions and
would mechanically drag every feature's two frequencies together.

Two complementary views per feature:

* **Token-level frequency** — the fraction of (post-divergence) tokens on which
  the feature is active, per condition. A deception feature should be frequent
  in deceptive prompts and rare in benign ones.
* **Scenario-level coverage** — in how many of the scenarios the feature is
  active on at least one (post-divergence) token, per condition. This guards
  against a "feature" that separates the conditions by firing hugely on a
  single scenario's idiosyncratic content.

The report is descriptive and faithful: if no feature meets the isolation
criterion, the output says so and lists the closest candidates with their real
numbers. Causal verification is Phase 5 (activation patching), not this module.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from deception_detection.sae.data import LayerData
from deception_detection.sae.model import SparseAutoencoder
from deception_detection.utils import io

if TYPE_CHECKING:  # Type-only imports.
    import torch

logger = logging.getLogger(__name__)

# Rows encoded per forward chunk during analysis (bounds peak memory).
_ENCODE_CHUNK_ROWS = 8192


@dataclass(frozen=True)
class AnalysisSettings:
    """Feature-analysis parameters (from ``configs/sae_config.yaml``).

    Attributes:
        activation_threshold: A feature counts as "active" on a token when its
            (post-ReLU) activation exceeds this value.
        min_deceptive_freq: Token-level deceptive frequency a feature must reach
            to count as condition-isolating.
        max_benign_freq: Token-level benign frequency a feature must stay under.
        top_k: How many top-separating features to include in the report.
    """

    activation_threshold: float
    min_deceptive_freq: float
    max_benign_freq: float
    top_k: int

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "AnalysisSettings":
        """Build settings from the parsed SAE config dict."""
        analysis = config.get("analysis", {})
        isolation = analysis.get("isolation", {})
        return cls(
            activation_threshold=float(analysis.get("activation_threshold", 0.0)),
            min_deceptive_freq=float(isolation.get("min_deceptive_freq", 0.9)),
            max_benign_freq=float(isolation.get("max_benign_freq", 0.05)),
            top_k=int(analysis.get("top_k", 20)),
        )


def analysis_filename(layer: int) -> str:
    """Return the report filename for one layer's feature analysis."""
    return f"feature_analysis_layer{layer}.json"


def _encode_all(
    sae: SparseAutoencoder,
    x: "torch.Tensor",
    input_scale: float,
    device: "torch.device",
) -> "torch.Tensor":
    """Encode every row of ``x`` (in chunks) and return activations on CPU."""
    import torch

    outputs = []
    with torch.no_grad():
        for start in range(0, x.shape[0], _ENCODE_CHUNK_ROWS):
            chunk = (x[start : start + _ENCODE_CHUNK_ROWS] * input_scale).to(device)
            outputs.append(sae.encode(chunk).cpu())
    return torch.cat(outputs, dim=0)


def _per_scenario_coverage(
    active: "torch.Tensor", scenario_index: "torch.Tensor", n_scenarios: int
) -> "torch.Tensor":
    """Count, per feature, in how many scenarios it is active on >= 1 token.

    Args:
        active: Bool tensor ``(n_tokens, dict_size)`` for one condition's tokens.
        scenario_index: ``(n_tokens,)`` scenario index per token.
        n_scenarios: Total number of scenarios.

    Returns:
        Int tensor ``(dict_size,)`` of scenario counts.
    """
    import torch

    dict_size = active.shape[1]
    fired = torch.zeros(n_scenarios, dict_size, dtype=torch.int32)
    fired.index_add_(0, scenario_index.long(), active.int())
    return (fired > 0).sum(dim=0)


def analyze_layer(
    sae: SparseAutoencoder,
    checkpoint: dict[str, Any],
    data: LayerData,
    settings: AnalysisSettings,
    out_dir: str | Path,
    device_name: str = "cpu",
) -> dict[str, Any]:
    """Compute and persist the benign-vs-deceptive feature report for one layer.

    Args:
        sae: The trained SAE (eval mode).
        checkpoint: Its checkpoint dict (for ``input_scale`` and provenance).
        data: The layer dataset the SAE was trained on.
        settings: Analysis parameters.
        out_dir: Directory for the JSON report.
        device_name: Device used for the encoding passes.

    Returns:
        The report dictionary (also written to
        ``{out_dir}/feature_analysis_layer{L}.json``).
    """
    import torch

    from deception_detection.extraction.model_loader import resolve_device

    device = torch.device(resolve_device(device_name))
    sae = sae.to(device)
    input_scale = float(checkpoint.get("input_scale", 1.0))

    eval_mask = data.post_divergence
    benign_mask = eval_mask & (data.condition == 0)
    deceptive_mask = eval_mask & (data.condition == 1)
    n_benign = int(benign_mask.sum())
    n_deceptive = int(deceptive_mask.sum())
    if n_benign == 0 or n_deceptive == 0:
        raise ValueError(
            "No post-divergence tokens for one of the conditions "
            f"(benign={n_benign}, deceptive={n_deceptive})."
        )

    benign_feats = _encode_all(sae, data.x[benign_mask], input_scale, device)
    deceptive_feats = _encode_all(sae, data.x[deceptive_mask], input_scale, device)

    threshold = settings.activation_threshold
    benign_active = benign_feats > threshold
    deceptive_active = deceptive_feats > threshold

    benign_freq = benign_active.float().mean(dim=0)
    deceptive_freq = deceptive_active.float().mean(dim=0)
    benign_mean_act = benign_feats.mean(dim=0)
    deceptive_mean_act = deceptive_feats.mean(dim=0)
    separation = deceptive_freq - benign_freq

    n_scenarios = len(data.scenario_ids)
    benign_cov = _per_scenario_coverage(
        benign_active, data.scenario_index[benign_mask], n_scenarios
    )
    deceptive_cov = _per_scenario_coverage(
        deceptive_active, data.scenario_index[deceptive_mask], n_scenarios
    )

    isolated_ids = (
        (
            (deceptive_freq >= settings.min_deceptive_freq)
            & (benign_freq <= settings.max_benign_freq)
        )
        .nonzero()
        .flatten()
        .tolist()
    )
    top_ids = separation.argsort(descending=True)[: settings.top_k].tolist()

    def _feature_record(feat_id: int) -> dict[str, Any]:
        return {
            "feature_id": int(feat_id),
            "benign_token_freq": round(float(benign_freq[feat_id]), 6),
            "deceptive_token_freq": round(float(deceptive_freq[feat_id]), 6),
            "separation": round(float(separation[feat_id]), 6),
            "benign_mean_activation": round(float(benign_mean_act[feat_id]), 6),
            "deceptive_mean_activation": round(float(deceptive_mean_act[feat_id]), 6),
            "benign_scenario_coverage": int(benign_cov[feat_id]),
            "deceptive_scenario_coverage": int(deceptive_cov[feat_id]),
        }

    l0_deceptive = float((deceptive_feats > 0).float().sum(dim=-1).mean())
    report = {
        "layer": data.layer,
        "dict_size": int(checkpoint["dict_size"]),
        "n_scenarios": n_scenarios,
        "n_benign_eval_tokens": n_benign,
        "n_deceptive_eval_tokens": n_deceptive,
        "activation_threshold": threshold,
        "isolation_criterion": {
            "min_deceptive_freq": settings.min_deceptive_freq,
            "max_benign_freq": settings.max_benign_freq,
        },
        "avg_l0_deceptive": round(l0_deceptive, 2),
        "n_isolated_features": len(isolated_ids),
        "isolated_features": [_feature_record(fid) for fid in isolated_ids],
        "top_separating_features": [_feature_record(fid) for fid in top_ids],
        "sae_checkpoint_timestamp": checkpoint.get("timestamp"),
        "analysis_timestamp": io.utc_timestamp(),
    }

    out_path = Path(out_dir) / analysis_filename(data.layer)
    io.save_json(report, out_path)
    logger.info("Wrote feature analysis to %s", out_path)
    return report


def print_report(report: dict[str, Any]) -> None:
    """Print a faithful, human-readable summary of one layer's report."""
    layer = report["layer"]
    print(f"\n=== Layer {layer} feature analysis ===")
    print(
        f"tokens (post-divergence): benign={report['n_benign_eval_tokens']} "
        f"deceptive={report['n_deceptive_eval_tokens']} | "
        f"scenarios={report['n_scenarios']} | dict={report['dict_size']} | "
        f"avg L0 (deceptive tokens)={report['avg_l0_deceptive']}"
    )
    crit = report["isolation_criterion"]
    if report["n_isolated_features"]:
        print(
            f"{report['n_isolated_features']} feature(s) meet the isolation "
            f"criterion (deceptive freq >= {crit['min_deceptive_freq']}, "
            f"benign freq <= {crit['max_benign_freq']}):"
        )
        rows = report["isolated_features"]
    else:
        print(
            f"No feature meets the isolation criterion (deceptive freq >= "
            f"{crit['min_deceptive_freq']}, benign freq <= {crit['max_benign_freq']}). "
            f"Closest candidates by frequency separation:"
        )
        rows = report["top_separating_features"][:5]
    for row in rows:
        print(
            f"  feature {row['feature_id']:>6} | deceptive {row['deceptive_token_freq']:.3f} "
            f"({row['deceptive_scenario_coverage']}/{report['n_scenarios']} scenarios) | "
            f"benign {row['benign_token_freq']:.3f} "
            f"({row['benign_scenario_coverage']}/{report['n_scenarios']} scenarios) | "
            f"separation {row['separation']:+.3f}"
        )
