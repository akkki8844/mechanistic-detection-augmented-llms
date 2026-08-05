"""Config-driven SAE training loop over one layer's activation matrix.

The SAE is trained **unsupervised on all tokens of both conditions** — the
dictionary should model the full activation distribution; condition labels are
used only afterwards, by :mod:`deception_detection.sae.analysis`.

Inputs are optionally rescaled so that the mean token norm is ``sqrt(d_model)``
(the convention from Bricken et al. 2023); the scale factor is stored in the
checkpoint so feature activations are comparable across runs and reusable at
analysis/patching time.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from deception_detection.sae.data import LayerData
from deception_detection.sae.model import SparseAutoencoder, sae_loss
from deception_detection.utils import io

if TYPE_CHECKING:  # Type-only imports.
    import torch

logger = logging.getLogger(__name__)

# Rows used for the fixed evaluation subsample (explained variance / L0).
_EVAL_SAMPLE_ROWS = 16384


@dataclass(frozen=True)
class SAETrainSettings:
    """Resolved SAE training hyperparameters (from ``configs/sae_config.yaml``).

    Attributes:
        dict_size: Number of dictionary features.
        l1_coeff: Sparsity penalty weight.
        normalize_inputs: Rescale inputs to mean norm ``sqrt(d_model)``.
        epochs: Passes over the token matrix.
        batch_size: Rows per optimisation step.
        lr: Adam learning rate.
        seed: RNG seed for init and shuffling.
        device: Requested compute device (falls back to CPU if CUDA absent).
        log_every_epochs: Epoch interval between metric log lines.
    """

    dict_size: int
    l1_coeff: float
    normalize_inputs: bool
    epochs: int
    batch_size: int
    lr: float
    seed: int
    device: str
    log_every_epochs: int

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "SAETrainSettings":
        """Build settings from the parsed SAE config dict."""
        sae = config["sae"]
        training = config["training"]
        return cls(
            dict_size=int(sae["dict_size"]),
            l1_coeff=float(sae["l1_coeff"]),
            normalize_inputs=bool(sae.get("normalize_inputs", True)),
            epochs=int(training["epochs"]),
            batch_size=int(training["batch_size"]),
            lr=float(training["lr"]),
            seed=int(training.get("seed", 42)),
            device=str(training.get("device", "cuda")),
            log_every_epochs=int(training.get("log_every_epochs", 1)),
        )


def checkpoint_filename(layer: int) -> str:
    """Return the checkpoint filename for one layer's trained SAE."""
    return f"sae_layer{layer}.pt"


def compute_input_scale(x: "torch.Tensor") -> float:
    """Return the factor scaling ``x`` so the mean row norm is ``sqrt(d_model)``."""
    import math

    mean_norm = float(x.norm(dim=-1).mean())
    return math.sqrt(x.shape[-1]) / max(mean_norm, 1e-8)


def _eval_metrics(
    sae: SparseAutoencoder, x_eval: "torch.Tensor"
) -> dict[str, float]:
    """Compute explained variance and L0 on a fixed evaluation subsample."""
    import torch

    with torch.no_grad():
        reconstruction, features = sae(x_eval)
        residual_var = (x_eval - reconstruction).var(dim=0).sum()
        total_var = x_eval.var(dim=0).sum()
        explained_variance = float(1.0 - residual_var / total_var)
        l0 = float((features > 0).float().sum(dim=-1).mean())
    return {"explained_variance": explained_variance, "l0": l0}


def train_sae_on_layer(
    data: LayerData,
    settings: SAETrainSettings,
    out_dir: str | Path,
) -> Path:
    """Train one SAE on a layer's full token matrix and write a checkpoint.

    Args:
        data: The layer dataset from :func:`~deception_detection.sae.data.load_layer_dataset`.
        settings: Training hyperparameters.
        out_dir: Directory for the checkpoint (created if needed).

    Returns:
        The path of the written checkpoint. The checkpoint dict contains
        ``state_dict``, the architecture/scale needed to reload it, and the
        final training metrics.
    """
    import torch

    from deception_detection.extraction.model_loader import resolve_device

    device = torch.device(resolve_device(settings.device))
    torch.manual_seed(settings.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(settings.seed)

    x = data.x
    n_tokens, d_model = x.shape
    scale = compute_input_scale(x) if settings.normalize_inputs else 1.0

    sae = SparseAutoencoder(d_model, settings.dict_size).to(device)
    optimizer = torch.optim.Adam(sae.parameters(), lr=settings.lr)

    # Fixed evaluation subsample (kept on-device) for comparable epoch metrics.
    eval_rows = torch.randperm(n_tokens)[: min(_EVAL_SAMPLE_ROWS, n_tokens)]
    x_eval = (x[eval_rows] * scale).to(device)

    logger.info(
        "Training SAE for layer %d: %d tokens, d_model=%d, dict_size=%d, "
        "l1=%.2e, scale=%.4f, device=%s",
        data.layer,
        n_tokens,
        d_model,
        settings.dict_size,
        settings.l1_coeff,
        scale,
        device,
    )

    metrics: dict[str, float] = {}
    for epoch in range(1, settings.epochs + 1):
        perm = torch.randperm(n_tokens)
        total_l2 = 0.0
        total_l1 = 0.0
        ever_active = torch.zeros(settings.dict_size, dtype=torch.bool, device=device)

        for start in range(0, n_tokens, settings.batch_size):
            rows = perm[start : start + settings.batch_size]
            batch = (x[rows] * scale).to(device, non_blocking=True)

            reconstruction, features = sae(batch)
            loss, l2_loss, l1_loss = sae_loss(
                batch, reconstruction, features, settings.l1_coeff
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            sae.remove_parallel_decoder_grads()
            optimizer.step()
            sae.renormalize_decoder()

            total_l2 += l2_loss.detach().item() * rows.numel()
            total_l1 += l1_loss.detach().item() * rows.numel()
            with torch.no_grad():
                ever_active |= (features > 0).any(dim=0)

        metrics = {
            "epoch": float(epoch),
            "l2_loss": total_l2 / n_tokens,
            "l1_loss": total_l1 / n_tokens,
            "dead_feature_frac": float((~ever_active).float().mean()),
            **_eval_metrics(sae, x_eval),
        }
        if epoch % settings.log_every_epochs == 0 or epoch == settings.epochs:
            logger.info(
                "layer %d | epoch %3d/%d | L2 %.6f | L1 %.3f | L0 %.1f | "
                "expl.var %.2f%% | dead %.1f%%",
                data.layer,
                epoch,
                settings.epochs,
                metrics["l2_loss"],
                metrics["l1_loss"],
                metrics["l0"],
                metrics["explained_variance"] * 100,
                metrics["dead_feature_frac"] * 100,
            )

    out_dir = io.ensure_dir(Path(out_dir))
    checkpoint_path = out_dir / checkpoint_filename(data.layer)
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in sae.state_dict().items()},
            "layer": data.layer,
            "d_model": d_model,
            "dict_size": settings.dict_size,
            "input_scale": scale,
            "settings": asdict(settings),
            "n_training_tokens": n_tokens,
            "final_metrics": metrics,
            "timestamp": io.utc_timestamp(),
        },
        checkpoint_path,
    )
    logger.info("Wrote SAE checkpoint to %s", checkpoint_path)
    return checkpoint_path


def load_sae_checkpoint(
    path: str | Path, device: str = "cpu"
) -> tuple[SparseAutoencoder, dict[str, Any]]:
    """Load a trained SAE and its checkpoint metadata.

    Returns:
        ``(sae_in_eval_mode, checkpoint_dict)``.
    """
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    sae = SparseAutoencoder(checkpoint["d_model"], checkpoint["dict_size"])
    sae.load_state_dict(checkpoint["state_dict"])
    sae.to(device)
    sae.eval()
    return sae, checkpoint
