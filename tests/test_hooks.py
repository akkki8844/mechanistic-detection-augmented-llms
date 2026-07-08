"""Tests for hook naming and activation processing.

Name/key helpers are pure and always run. Tensor helpers require torch and are
skipped (not failed) when torch is unavailable, per the Phase 2 spec that tests
run without a GPU or the model.
"""

from __future__ import annotations

import pytest

from deception_detection.extraction import hooks

# Mock dimensions for tensor tests (real d_model is 4096; smaller keeps it fast).
_MOCK_D_MODEL = 4096
_MOCK_SEQ = 7


# --------------------------------------------------------------------------- #
# Pure name/key helpers (no torch).
# --------------------------------------------------------------------------- #
def test_layer_to_hook_name_format() -> None:
    """Hook names follow the TransformerLens resid_post convention."""
    assert hooks.layer_to_hook_name(16) == "blocks.16.hook_resid_post"
    assert hooks.layer_to_hook_name(0) == "blocks.0.hook_resid_post"


def test_layer_to_hook_name_rejects_negative() -> None:
    """Negative layer indices are rejected."""
    with pytest.raises(ValueError):
        hooks.layer_to_hook_name(-1)


def test_hook_names_for_layers_preserves_order() -> None:
    """A list of layers maps to hook names in the same order."""
    layers = [8, 12, 16, 20, 24, 28]
    names = hooks.hook_names_for_layers(layers)
    assert names == [f"blocks.{layer}.hook_resid_post" for layer in layers]


def test_hook_names_for_layers_rejects_empty_and_duplicates() -> None:
    """Empty and duplicate layer lists are rejected."""
    with pytest.raises(ValueError):
        hooks.hook_names_for_layers([])
    with pytest.raises(ValueError):
        hooks.hook_names_for_layers([8, 8, 12])


def test_hook_name_to_layer_roundtrip() -> None:
    """hook_name_to_layer inverts layer_to_hook_name."""
    for layer in (0, 8, 31):
        assert hooks.hook_name_to_layer(hooks.layer_to_hook_name(layer)) == layer


def test_hook_name_to_layer_rejects_bad_names() -> None:
    """Non-resid_post names are rejected."""
    with pytest.raises(ValueError):
        hooks.hook_name_to_layer("blocks.16.hook_mlp_out")
    with pytest.raises(ValueError):
        hooks.hook_name_to_layer("nonsense")


def test_layer_key_format() -> None:
    """Activation-dict keys are 'layer_{L}'."""
    assert hooks.layer_key(16) == "layer_16"


def test_make_names_filter_predicate() -> None:
    """The names filter admits exactly the requested hooks."""
    names = hooks.hook_names_for_layers([8, 12])
    predicate = hooks.make_names_filter(names)
    assert predicate("blocks.8.hook_resid_post") is True
    assert predicate("blocks.12.hook_resid_post") is True
    assert predicate("blocks.16.hook_resid_post") is False
    assert predicate("blocks.8.hook_mlp_out") is False


# --------------------------------------------------------------------------- #
# Tensor helpers (require torch).
# --------------------------------------------------------------------------- #
def test_process_activation_squeezes_and_casts() -> None:
    """A (1, seq, d) float16 activation becomes a (seq, d) float32 CPU tensor."""
    torch = pytest.importorskip("torch")
    raw = torch.randn(1, _MOCK_SEQ, _MOCK_D_MODEL, dtype=torch.float16)
    processed = hooks.process_activation(raw)
    assert processed.shape == (_MOCK_SEQ, _MOCK_D_MODEL)
    assert processed.dtype == torch.float32
    assert processed.device.type == "cpu"


def test_process_activation_accepts_2d() -> None:
    """An already-2D activation is passed through (with dtype/device handling)."""
    torch = pytest.importorskip("torch")
    raw = torch.randn(_MOCK_SEQ, _MOCK_D_MODEL, dtype=torch.float32)
    processed = hooks.process_activation(raw)
    assert processed.shape == (_MOCK_SEQ, _MOCK_D_MODEL)


def test_process_activation_rejects_bad_shapes() -> None:
    """Non-unit batch dims and wrong ranks are rejected."""
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError):
        hooks.process_activation(torch.randn(2, _MOCK_SEQ, _MOCK_D_MODEL))
    with pytest.raises(ValueError):
        hooks.process_activation(torch.randn(2, 3, 4, 5))


def test_extract_activations_from_cache() -> None:
    """Activations are pulled from a hook-name-keyed cache into layer_{L} keys."""
    torch = pytest.importorskip("torch")
    cache = {
        "blocks.8.hook_resid_post": torch.randn(1, _MOCK_SEQ, _MOCK_D_MODEL, dtype=torch.float16),
        "blocks.12.hook_resid_post": torch.randn(1, _MOCK_SEQ, _MOCK_D_MODEL, dtype=torch.float16),
    }
    out = hooks.extract_activations_from_cache(cache, [8, 12])
    assert set(out) == {"layer_8", "layer_12"}
    for tensor in out.values():
        assert tensor.shape == (_MOCK_SEQ, _MOCK_D_MODEL)
        assert tensor.dtype == torch.float32


def test_extract_activations_missing_layer_raises() -> None:
    """A requested layer absent from the cache raises KeyError."""
    torch = pytest.importorskip("torch")
    cache = {"blocks.8.hook_resid_post": torch.randn(1, _MOCK_SEQ, _MOCK_D_MODEL)}
    with pytest.raises(KeyError):
        hooks.extract_activations_from_cache(cache, [8, 12])


def test_contains_nonfinite_detects_nan_and_inf() -> None:
    """NaN/Inf detection flags bad tensors and passes clean ones."""
    torch = pytest.importorskip("torch")
    clean = torch.randn(_MOCK_SEQ, _MOCK_D_MODEL)
    assert hooks.contains_nonfinite(clean) is False

    with_nan = clean.clone()
    with_nan[0, 0] = float("nan")
    assert hooks.contains_nonfinite(with_nan) is True

    with_inf = clean.clone()
    with_inf[1, 1] = float("inf")
    assert hooks.contains_nonfinite(with_inf) is True
