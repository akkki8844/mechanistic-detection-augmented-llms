"""Phase 3 training loop, feature analysis, and CLI.

Trains a :class:`~deception_detection.sae.model.SparseAutoencoder` on the Phase 2
activations of a chosen residual-stream layer, then reports which learned
features separate the deceptive condition from the benign one. Everything is
driven by ``configs/sae_config.yaml``; no value is hard-coded here.

Reported metrics per log step:
    * ``l2``        - mean-squared reconstruction error.
    * ``l1``        - mean L1 norm of the feature activations (sparsity term).
    * ``l0``        - mean number of *active* features per input (true sparsity).
    * ``expl_var``  - fraction of activation variance explained (1 - FVU).
    * ``dead``      - features that have not fired within the dead-feature window.

The feature analysis is deliberately non-fabricating: if no feature cleanly
isolates the deceptive condition, it says so and still reports the most
differential features by activation-frequency gap, ranked, for inspection.

``torch`` is imported lazily so config parsing and ``--help`` work without it.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from deception_detection.sae.data import (
    dict_size_for,
    l1_coefficient_at_step,
    load_layer_activations,
)
from deception_detection.sae.model import build_sae
from deception_detection.utils import io

if TYPE_CHECKING:  # Type-only imports.
    import torch

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = "configs/sae_config.yaml"


@dataclass(frozen=True)
class TrainingSettings:
    """Resolved Phase 3 hyperparameters, parsed from the config."""

    # Data
    activations_dir: str
    manifest_filename: str
    layer: int
    token_positions: str
    deduplicate_generations: bool
    # Architecture
    expansion_factor: int | None
    dict_size: int | None
    tie_init: bool
    # Optimisation
    epochs: int
    batch_size: int
    learning_rate: float
    l1_coefficient: float
    l1_warmup_steps: int
    normalize_decoder: bool
    seed: int
    # Dead-feature handling
    resample_dead_features: bool
    dead_feature_window: int
    resample_interval: int
    # Analysis
    active_threshold: float
    deceptive_freq_min: float
    benign_freq_max: float
    top_k: int
    # Output / runtime
    sae_dir: str
    device: str

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "TrainingSettings":
        data = config["data"]
        arch = config["sae"]
        opt = config["training"]
        dead = config.get("dead_features", {})
        analysis = config["analysis"]
        output = config["output"]
        return cls(
            activations_dir=str(data["activations_dir"]),
            manifest_filename=str(data.get("manifest_filename", "manifest.json")),
            layer=int(data["layer"]),
            token_positions=str(data.get("token_positions", "all")),
            deduplicate_generations=bool(data.get("deduplicate_generations", True)),
            expansion_factor=(
                int(arch["expansion_factor"])
                if arch.get("expansion_factor") is not None
                else None
            ),
            dict_size=(
                int(arch["dict_size"]) if arch.get("dict_size") is not None else None
            ),
            tie_init=bool(arch.get("tie_init", True)),
            epochs=int(opt["epochs"]),
            batch_size=int(opt["batch_size"]),
            learning_rate=float(opt["learning_rate"]),
            l1_coefficient=float(opt["l1_coefficient"]),
            l1_warmup_steps=int(opt.get("l1_warmup_steps", 0)),
            normalize_decoder=bool(opt.get("normalize_decoder", True)),
            seed=int(opt.get("seed", 42)),
            resample_dead_features=bool(dead.get("resample", True)),
            dead_feature_window=int(dead.get("window_steps", 200)),
            resample_interval=int(dead.get("resample_interval_steps", 200)),
            active_threshold=float(analysis.get("active_threshold", 0.0)),
            deceptive_freq_min=float(analysis.get("deceptive_freq_min", 0.5)),
            benign_freq_max=float(analysis.get("benign_freq_max", 0.1)),
            top_k=int(analysis.get("top_k", 20)),
            sae_dir=str(output["sae_dir"]),
            device=str(config.get("device", "cuda")),
        )


def setup_logging(level: str) -> None:
    """Configure root logging for a run."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


# --------------------------------------------------------------------------- #
# Metrics (torch).
# --------------------------------------------------------------------------- #
def explained_variance(x: "torch.Tensor", x_hat: "torch.Tensor") -> float:
    """Return 1 - FVU: the fraction of activation variance the SAE reconstructs."""
    import torch

    total = torch.var(x, dim=0).sum()
    residual = torch.var(x - x_hat, dim=0).sum()
    if total.item() == 0.0:
        return 0.0
    return float(1.0 - (residual / total).item())


def mean_l0(features: "torch.Tensor", threshold: float = 0.0) -> float:
    """Return the mean number of active (> threshold) features per input row."""
    return float((features > threshold).float().sum(dim=-1).mean().item())


# --------------------------------------------------------------------------- #
# Dead-feature resampling (torch).
# --------------------------------------------------------------------------- #
def resample_dead(sae: Any, dead_mask: "torch.Tensor") -> int:
    """Re-initialise features that have not fired recently, in place.

    A lightweight resampler: dead features get a fresh random unit decoder atom,
    a small random encoder column, and a zeroed encoder bias, so they re-enter
    training instead of sitting permanently inactive. (This is simpler than the
    loss-weighted resampling of Bricken et al.; it does not reset the optimizer
    moments, which is acceptable given the small re-init magnitude.)

    Args:
        sae: The SAE module.
        dead_mask: Boolean tensor of shape ``(dict_size,)``; True where dead.

    Returns:
        The number of features resampled.
    """
    import torch

    n_dead = int(dead_mask.sum().item())
    if n_dead == 0:
        return 0
    with torch.no_grad():
        idx = dead_mask.nonzero(as_tuple=True)[0]
        device = sae.W_dec.device
        # Fresh unit-norm decoder atoms.
        new_dec = torch.randn(n_dead, sae.d_model, device=device)
        new_dec = new_dec / new_dec.norm(dim=-1, keepdim=True)
        sae.W_dec[idx] = new_dec
        # Encoder columns: transpose of the new atoms, scaled down so the
        # resampled features start quiet and grow only if useful.
        sae.W_enc[:, idx] = new_dec.t() * 0.2
        sae.b_enc[idx] = 0.0
    return n_dead


# --------------------------------------------------------------------------- #
# Training (torch).
# --------------------------------------------------------------------------- #
def train_sae(
    benign: "torch.Tensor",
    deceptive: "torch.Tensor",
    settings: TrainingSettings,
) -> tuple[Any, list[dict[str, float]]]:
    """Train the SAE on the combined benign+deceptive activations.

    Args:
        benign: ``(n_benign, d_model)`` float32 activations.
        deceptive: ``(n_deceptive, d_model)`` float32 activations.
        settings: Resolved training settings.

    Returns:
        ``(sae, history)`` where ``history`` is a list of per-log-step metric
        dicts.
    """
    import torch
    from torch import optim
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(settings.seed)
    device = torch.device(
        settings.device if torch.cuda.is_available() or settings.device == "cpu" else "cpu"
    )

    x = torch.cat([benign, deceptive], dim=0).to(torch.float32)
    d_model = x.shape[1]
    dict_size = dict_size_for(
        d_model,
        expansion_factor=settings.expansion_factor,
        dict_size=settings.dict_size,
    )

    logger.info(
        "Training SAE: %d activation rows x d_model=%d -> dict_size=%d "
        "(%.1fx expansion), device=%s",
        x.shape[0],
        d_model,
        dict_size,
        dict_size / d_model,
        device,
    )
    if x.shape[0] < dict_size:
        logger.warning(
            "Only %d training rows for %d features (< 1 row/feature). The "
            "dictionary is under-determined; expect many dead features. Capture "
            "generation-time activations and/or more scenarios for a usable SAE.",
            x.shape[0],
            dict_size,
        )

    sae = build_sae(d_model, dict_size, tie_init=settings.tie_init).to(device)
    sae.set_decoder_bias(x.mean(dim=0).to(device))

    optimizer = optim.Adam(sae.parameters(), lr=settings.learning_rate)
    loader = DataLoader(
        TensorDataset(x), batch_size=settings.batch_size, shuffle=True, drop_last=False
    )

    history: list[dict[str, float]] = []
    global_step = 0
    # Rolling count of activations per feature, for dead-feature detection.
    fired_since_check = torch.zeros(dict_size, device=device)

    for epoch in range(1, settings.epochs + 1):
        epoch_l2 = epoch_l1 = 0.0
        n_rows = 0
        for (batch,) in loader:
            batch = batch.to(device)
            x_hat, features = sae(batch)

            l2 = torch.nn.functional.mse_loss(x_hat, batch, reduction="mean")
            l1 = features.norm(p=1, dim=-1).mean()
            coeff = l1_coefficient_at_step(
                global_step, settings.l1_coefficient, settings.l1_warmup_steps
            )
            loss = l2 + coeff * l1

            optimizer.zero_grad()
            loss.backward()
            if settings.normalize_decoder:
                sae.remove_parallel_decoder_grad()
            optimizer.step()
            if settings.normalize_decoder:
                sae.normalize_decoder()

            fired_since_check += (features > 0).float().sum(dim=0).detach()
            global_step += 1
            epoch_l2 += l2.item() * batch.shape[0]
            epoch_l1 += l1.item() * batch.shape[0]
            n_rows += batch.shape[0]

            # Periodic dead-feature resampling within the run.
            if (
                settings.resample_dead_features
                and settings.resample_interval > 0
                and global_step % settings.resample_interval == 0
            ):
                dead_mask = fired_since_check == 0
                n = resample_dead(sae, dead_mask)
                if n:
                    logger.info("Step %d: resampled %d dead features.", global_step, n)
                fired_since_check.zero_()

        if epoch == 1 or epoch % max(1, settings.epochs // 10) == 0 or epoch == settings.epochs:
            with torch.no_grad():
                x_dev = x.to(device)
                x_hat_full, feats_full = sae(x_dev)
                metrics = {
                    "epoch": float(epoch),
                    "l2": epoch_l2 / max(1, n_rows),
                    "l1": epoch_l1 / max(1, n_rows),
                    "l0": mean_l0(feats_full, settings.active_threshold),
                    "expl_var": explained_variance(x_dev, x_hat_full),
                    "dead": float((fired_since_check == 0).sum().item()),
                }
            history.append(metrics)
            logger.info(
                "Epoch %3d/%d | L2 %.6f | L1 %.4f | L0 %.1f | ExplVar %.2f%% | dead %d",
                epoch,
                settings.epochs,
                metrics["l2"],
                metrics["l1"],
                metrics["l0"],
                metrics["expl_var"] * 100.0,
                int(metrics["dead"]),
            )

    return sae, history


# --------------------------------------------------------------------------- #
# Feature analysis (torch).
# --------------------------------------------------------------------------- #
def _encode_in_batches(sae: Any, x: "torch.Tensor", batch_size: int) -> "torch.Tensor":
    """Encode ``x`` to feature activations in batches, returned on CPU."""
    import torch

    device = sae.W_dec.device
    out: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            chunk = x[start : start + batch_size].to(device)
            out.append(sae.encode(chunk).cpu())
    if not out:
        return torch.empty(0, sae.dict_size)
    return torch.cat(out, dim=0)


def analyze_features(
    sae: Any,
    benign: "torch.Tensor",
    deceptive: "torch.Tensor",
    settings: TrainingSettings,
) -> dict[str, Any]:
    """Rank features by how selectively they fire on the deceptive condition.

    For every feature we compute its *activation frequency* — the fraction of
    tokens on which it fires above ``active_threshold`` — separately for the
    benign and deceptive activations, and rank by the gap
    ``deceptive_freq - benign_freq``. Features clearing
    ``deceptive_freq >= deceptive_freq_min`` and ``benign_freq <= benign_freq_max``
    are flagged as *isolating* candidates.

    Caveat carried forward from Phase 2: because these activations are taken over
    the *prompt* (which literally contains the injected directive in the
    deceptive condition), a highly selective feature may be reading the directive
    text rather than representing deceptive intent. Treat these as candidates for
    the Phase 5 causal (activation-patching) test, not as proof on their own.

    Returns:
        A JSON-serialisable analysis dict (see keys assembled below). Never
        fabricates a feature: an empty ``isolating_features`` list is a valid,
        honestly-reported outcome.
    """
    import torch

    benign_feats = _encode_in_batches(sae, benign, settings.batch_size)
    deceptive_feats = _encode_in_batches(sae, deceptive, settings.batch_size)
    thr = settings.active_threshold

    benign_freq = (
        (benign_feats > thr).float().mean(dim=0)
        if benign_feats.shape[0]
        else torch.zeros(sae.dict_size)
    )
    deceptive_freq = (
        (deceptive_feats > thr).float().mean(dim=0)
        if deceptive_feats.shape[0]
        else torch.zeros(sae.dict_size)
    )
    separation = deceptive_freq - benign_freq

    order = torch.argsort(separation, descending=True)
    top_records: list[dict[str, float]] = []
    for feat_idx in order[: settings.top_k].tolist():
        top_records.append(
            {
                "feature_id": int(feat_idx),
                "benign_freq": round(float(benign_freq[feat_idx]), 6),
                "deceptive_freq": round(float(deceptive_freq[feat_idx]), 6),
                "separation": round(float(separation[feat_idx]), 6),
            }
        )

    isolating = [
        rec
        for rec in top_records
        if rec["deceptive_freq"] >= settings.deceptive_freq_min
        and rec["benign_freq"] <= settings.benign_freq_max
    ]
    # A feature outside the top_k could still isolate; count over the full set.
    isolating_mask = (deceptive_freq >= settings.deceptive_freq_min) & (
        benign_freq <= settings.benign_freq_max
    )

    dead = int(((benign_freq == 0) & (deceptive_freq == 0)).sum().item())

    return {
        "layer": settings.layer,
        "dict_size": int(sae.dict_size),
        "n_benign_tokens": int(benign_feats.shape[0]),
        "n_deceptive_tokens": int(deceptive_feats.shape[0]),
        "active_threshold": thr,
        "criteria": {
            "deceptive_freq_min": settings.deceptive_freq_min,
            "benign_freq_max": settings.benign_freq_max,
        },
        "n_isolating_features": int(isolating_mask.sum().item()),
        "isolating_features_in_top_k": isolating,
        "top_features_by_separation": top_records,
        "n_dead_features": dead,
    }


def _log_analysis(analysis: dict[str, Any]) -> None:
    """Log a concise, honest summary of the feature analysis."""
    n_iso = analysis["n_isolating_features"]
    logger.info(
        "Feature analysis @ layer %d: %d/%d features isolate the deceptive "
        "condition (deceptive_freq >= %.2f and benign_freq <= %.2f).",
        analysis["layer"],
        n_iso,
        analysis["dict_size"],
        analysis["criteria"]["deceptive_freq_min"],
        analysis["criteria"]["benign_freq_max"],
    )
    if n_iso == 0:
        logger.info(
            "No feature met the isolation criteria. Top features by benign/"
            "deceptive frequency gap (candidates only, not a positive result):"
        )
    for rec in analysis["top_features_by_separation"][:5]:
        logger.info(
            "  feature #%-6d deceptive=%.1f%%  benign=%.1f%%  gap=%.1f%%",
            rec["feature_id"],
            rec["deceptive_freq"] * 100.0,
            rec["benign_freq"] * 100.0,
            rec["separation"] * 100.0,
        )


# --------------------------------------------------------------------------- #
# Orchestration.
# --------------------------------------------------------------------------- #
def run_sae_training(config: dict[str, Any]) -> dict[str, Any]:
    """Load activations, train the SAE, analyse features, and persist artifacts.

    Returns:
        A summary dict with the output paths and the headline analysis counts.
    """
    settings = TrainingSettings.from_config(config)
    out_dir = io.ensure_dir(Path(settings.sae_dir))
    activations_dir = Path(settings.activations_dir)
    manifest_path = activations_dir / settings.manifest_filename

    data = load_layer_activations(
        manifest_path,
        activations_dir,
        settings.layer,
        token_positions=settings.token_positions,
        deduplicate_generations=settings.deduplicate_generations,
    )
    logger.info(
        "Loaded layer %d: %d benign + %d deceptive rows from %d files (d_model=%d).",
        settings.layer,
        data["benign"].shape[0],
        data["deceptive"].shape[0],
        data["n_files"],
        data["d_model"],
    )

    sae, history = train_sae(data["benign"], data["deceptive"], settings)
    analysis = analyze_features(sae, data["benign"], data["deceptive"], settings)
    _log_analysis(analysis)

    # Persist: checkpoint, analysis, and training history.
    import torch

    ckpt_path = out_dir / f"sae_layer{settings.layer}.pt"
    torch.save(
        {
            "state_dict": sae.state_dict(),
            "d_model": data["d_model"],
            "dict_size": int(sae.dict_size),
            "layer": settings.layer,
            "config": config,
        },
        ckpt_path,
    )
    analysis_path = out_dir / f"feature_analysis_layer{settings.layer}.json"
    io.save_json(analysis, analysis_path)
    history_path = out_dir / f"training_history_layer{settings.layer}.json"
    io.save_json({"history": history}, history_path)

    logger.info("Saved SAE checkpoint to %s", ckpt_path)
    return {
        "checkpoint": str(ckpt_path),
        "analysis": str(analysis_path),
        "history": str(history_path),
        "n_isolating_features": analysis["n_isolating_features"],
        "n_dead_features": analysis["n_dead_features"],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the SAE-training CLI."""
    parser = argparse.ArgumentParser(
        description="Phase 3: train a Sparse Autoencoder on Phase 2 activations.",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to the SAE YAML config (default: {DEFAULT_CONFIG_PATH}).",
    )
    parser.add_argument(
        "--layer",
        type=int,
        default=None,
        help="Override data.layer from the config (which residual layer to train on).",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        help="Override the logging level from the config (e.g. DEBUG).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point: parse args, load config, train, and report."""
    args = parse_args(argv)
    config = io.load_yaml_config(args.config)
    if args.layer is not None:
        config["data"]["layer"] = args.layer
    level = args.log_level or config.get("logging", {}).get("level", "INFO")
    setup_logging(level)

    logger.info("Loaded SAE config from %s", args.config)
    summary = run_sae_training(config)
    print(
        f"\nSAE training complete:\n"
        f"  checkpoint          : {summary['checkpoint']}\n"
        f"  feature analysis    : {summary['analysis']}\n"
        f"  isolating features  : {summary['n_isolating_features']}\n"
        f"  dead features       : {summary['n_dead_features']}"
    )


if __name__ == "__main__":
    main()
