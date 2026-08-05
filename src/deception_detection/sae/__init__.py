"""Phase 3: Sparse Autoencoder training over Phase 2 residual-stream activations.

Modules:
    data:     load the Phase 2 manifest + ``*_acts.pt`` files into per-layer
              token matrices with condition labels and divergence masks.
    model:    the Sparse Autoencoder (pre-bias, ReLU dictionary, unit-norm decoder).
    train:    the per-layer training loop (config-driven).
    analysis: benign-vs-deceptive feature statistics over the learned dictionary.
"""
