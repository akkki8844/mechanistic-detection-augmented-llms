"""The Sparse Autoencoder used to learn a dictionary over the residual stream.

Architecture (following Bricken et al., *Towards Monosemanticity*, 2023):

    f      = ReLU(W_enc (x - b_dec) + b_enc)      # sparse feature activations
    x_hat  = W_dec f + b_dec                       # reconstruction

Two design points are essential for the features to become monosemantic and are
what the previous draft was missing:

* **Unit-norm decoder columns.** Each dictionary atom (row of ``W_dec``) is kept
  at L2 norm 1 after every optimizer step. Without this, the L1 penalty on ``f``
  is trivially gamed by shrinking feature activations while growing the decoder
  norms, which collapses the sparsity objective and de-calibrates ``l1_coeff``.
* **Pre-encoder bias (``x - b_dec``).** Centering the input by the decoder bias
  before encoding — and initializing ``b_dec`` to the data mean — lets features
  represent *deviations* from the average activation rather than the average
  itself.

``torch`` is imported lazily so the surrounding package imports without it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # Type-only import; never executed at runtime.
    import torch
    from torch import Tensor


def _torch():
    """Import torch on demand (keeps the module importable without it)."""
    import torch

    return torch


class SparseAutoencoder:  # noqa: D101 - see module docstring; nn.Module at runtime.
    # Implemented as a factory returning an ``nn.Module`` instance so the class
    # body itself does not need ``torch`` at import time. See ``build``.
    def __new__(cls, *args, **kwargs):  # pragma: no cover - thin dispatch
        return build_sae(*args, **kwargs)


def build_sae(d_model: int, dict_size: int, *, tie_init: bool = True):
    """Construct the SAE ``nn.Module``.

    Args:
        d_model: Residual-stream width (4096 for Llama-3-8B).
        dict_size: Number of dictionary features (the over-complete hidden size).
        tie_init: If True, initialise the encoder as the transpose of the
            (unit-normalised) decoder — a common, well-behaved starting point.

    Returns:
        An ``nn.Module`` with ``encode``, ``decode``, ``forward``,
        ``normalize_decoder``, ``remove_parallel_decoder_grad``, and
        ``set_decoder_bias`` methods.
    """
    torch = _torch()
    import torch.nn as nn

    if d_model <= 0 or dict_size <= 0:
        raise ValueError(f"d_model and dict_size must be positive, got {d_model}, {dict_size}.")

    class _SparseAutoencoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.d_model = d_model
            self.dict_size = dict_size

            # Decoder: (dict_size, d_model). Each *row* is one feature's atom;
            # initialised random then normalised to unit L2 norm per row.
            w_dec = torch.randn(dict_size, d_model)
            w_dec = w_dec / w_dec.norm(dim=-1, keepdim=True)
            self.W_dec = nn.Parameter(w_dec)

            # Encoder: (d_model, dict_size). Tied init = decoder transpose.
            if tie_init:
                self.W_enc = nn.Parameter(self.W_dec.data.t().clone())
            else:
                w_enc = torch.randn(d_model, dict_size)
                self.W_enc = nn.Parameter(w_enc / w_enc.norm(dim=0, keepdim=True))

            self.b_enc = nn.Parameter(torch.zeros(dict_size))
            self.b_dec = nn.Parameter(torch.zeros(d_model))

        def encode(self, x: "Tensor") -> "Tensor":
            return torch.relu((x - self.b_dec) @ self.W_enc + self.b_enc)

        def decode(self, f: "Tensor") -> "Tensor":
            return f @ self.W_dec + self.b_dec

        def forward(self, x: "Tensor") -> tuple["Tensor", "Tensor"]:
            f = self.encode(x)
            return self.decode(f), f

        @torch.no_grad()
        def set_decoder_bias(self, mean_activation: "Tensor") -> None:
            """Initialise ``b_dec`` to the dataset mean (call once before training)."""
            self.b_dec.copy_(mean_activation.to(self.b_dec.dtype))

        @torch.no_grad()
        def normalize_decoder(self) -> None:
            """Rescale every decoder atom (row of ``W_dec``) back to unit L2 norm."""
            norms = self.W_dec.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            self.W_dec.div_(norms)

        @torch.no_grad()
        def remove_parallel_decoder_grad(self) -> None:
            """Strip the gradient component parallel to each unit-norm decoder atom.

            The renormalisation in :meth:`normalize_decoder` otherwise fights the
            optimizer: a step along the radial (parallel) direction is undone by
            renorm, wasting the update and distorting Adam's moment estimates.
            Projecting it out first (Bricken et al.) keeps training stable. Call
            after ``backward()`` and before ``optimizer.step()``.
            """
            if self.W_dec.grad is None:
                return
            parallel = (self.W_dec.grad * self.W_dec).sum(dim=-1, keepdim=True)
            self.W_dec.grad.sub_(parallel * self.W_dec)

    module = _SparseAutoencoder()
    return module
