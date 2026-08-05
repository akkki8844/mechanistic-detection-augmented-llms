"""Sparse Autoencoder for residual-stream dictionary learning.

Architecture (the standard formulation from Bricken et al. 2023, "Towards
Monosemanticity"):

    x_cent = x - b_dec
    f      = ReLU(W_enc @ x_cent + b_enc)          # feature activations
    x_hat  = W_dec @ f + b_dec                     # reconstruction

with **unit-norm decoder columns**. The decoder-norm constraint is what makes
the L1 penalty meaningful: without it the model can shrink feature activations
toward zero (satisfying L1) while inflating decoder norms to compensate, so the
"sparsity" achieved would be an artifact of scale, not of representation.

Loss = mean squared reconstruction error + l1_coeff * mean L1 of ``f``.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SparseAutoencoder(nn.Module):
    """Sparse Autoencoder with pre-encoder bias and unit-norm decoder columns.

    Attributes:
        d_model: Input (residual-stream) dimension.
        dict_size: Number of dictionary features (SAE hidden dimension).
    """

    def __init__(self, d_model: int, dict_size: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.dict_size = dict_size

        self.W_enc = nn.Parameter(torch.empty(d_model, dict_size))
        self.b_enc = nn.Parameter(torch.zeros(dict_size))
        self.W_dec = nn.Parameter(torch.empty(dict_size, d_model))
        self.b_dec = nn.Parameter(torch.zeros(d_model))

        # Initialise the decoder with unit-norm rows and tie the encoder to its
        # transpose — a standard init that starts features roughly orthonormal.
        nn.init.kaiming_uniform_(self.W_dec, nonlinearity="relu")
        with torch.no_grad():
            self.W_dec /= self.W_dec.norm(dim=-1, keepdim=True)
            self.W_enc.copy_(self.W_dec.t())

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return feature activations ``f`` for inputs ``x`` of shape (..., d_model)."""
        return torch.relu((x - self.b_dec) @ self.W_enc + self.b_enc)

    def decode(self, features: torch.Tensor) -> torch.Tensor:
        """Reconstruct inputs from feature activations."""
        return features @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(reconstruction, feature_activations)``."""
        features = self.encode(x)
        return self.decode(features), features

    @torch.no_grad()
    def renormalize_decoder(self) -> None:
        """Rescale decoder rows to unit norm (call after each optimizer step)."""
        norms = self.W_dec.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        self.W_dec /= norms

    @torch.no_grad()
    def remove_parallel_decoder_grads(self) -> None:
        """Project out the gradient component parallel to each decoder row.

        With the unit-norm constraint enforced by :meth:`renormalize_decoder`,
        any gradient component along a row is immediately undone by the
        renormalisation; removing it first keeps Adam's moment estimates from
        accumulating that useless direction (Bricken et al. 2023, appendix).
        """
        if self.W_dec.grad is None:
            return
        parallel = (self.W_dec.grad * self.W_dec).sum(dim=-1, keepdim=True)
        self.W_dec.grad -= parallel * self.W_dec


def sae_loss(
    x: torch.Tensor,
    reconstruction: torch.Tensor,
    features: torch.Tensor,
    l1_coeff: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the SAE objective.

    Args:
        x: Input batch, shape ``(batch, d_model)``.
        reconstruction: SAE output, same shape as ``x``.
        features: Feature activations, shape ``(batch, dict_size)``.
        l1_coeff: Weight of the sparsity penalty.

    Returns:
        ``(total_loss, l2_loss, l1_loss)`` — the scalar objective and its parts.
    """
    l2_loss = nn.functional.mse_loss(reconstruction, x, reduction="mean")
    l1_loss = features.abs().sum(dim=-1).mean()
    return l2_loss + l1_coeff * l1_loss, l2_loss, l1_loss
