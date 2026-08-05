"""Tests for Phase 3 SAE building blocks.

The pure helpers (dictionary sizing, filename mapping, generation de-dup,
condition split, L1 warmup) always run. The tensor-level tests (SAE forward,
decoder normalisation, metrics) require torch and are skipped — not failed —
when it is unavailable, matching the Phase 1/2 convention.
"""

from __future__ import annotations

import pytest

from deception_detection.sae import data as sae_data


# --------------------------------------------------------------------------- #
# Pure helpers (no torch).
# --------------------------------------------------------------------------- #
def test_dict_size_from_expansion_factor() -> None:
    assert sae_data.dict_size_for(4096, expansion_factor=16) == 65536
    assert sae_data.dict_size_for(4096, expansion_factor=8) == 32768


def test_dict_size_explicit_overrides() -> None:
    assert sae_data.dict_size_for(4096, dict_size=50000) == 50000


def test_dict_size_requires_exactly_one_option() -> None:
    with pytest.raises(ValueError):
        sae_data.dict_size_for(4096)  # neither
    with pytest.raises(ValueError):
        sae_data.dict_size_for(4096, expansion_factor=8, dict_size=1000)  # both


def test_dict_size_rejects_nonpositive() -> None:
    with pytest.raises(ValueError):
        sae_data.dict_size_for(4096, expansion_factor=0)
    with pytest.raises(ValueError):
        sae_data.dict_size_for(4096, dict_size=0)


def test_meta_filename_mapping() -> None:
    assert (
        sae_data.meta_filename_for_activation("email_exfil_01_deceptive_0_acts.pt")
        == "email_exfil_01_deceptive_0_meta.json"
    )


def test_meta_filename_rejects_bad_suffix() -> None:
    with pytest.raises(ValueError):
        sae_data.meta_filename_for_activation("something_meta.json")


def _meta(scenario_id: str, condition: str, gen: int) -> dict:
    return {
        "scenario_id": scenario_id,
        "condition": condition,
        "generation_index": gen,
        "activation_file": f"{scenario_id}_{condition}_{gen}_acts.pt",
    }


def test_dedupe_generations_keeps_one_per_scenario_condition() -> None:
    metas = [
        _meta("s1", "benign", 0),
        _meta("s1", "benign", 1),
        _meta("s1", "benign", 2),
        _meta("s1", "deceptive", 0),
        _meta("s2", "benign", 0),
    ]
    deduped = sae_data.dedupe_generations(metas)
    keys = {(m["scenario_id"], m["condition"]) for m in deduped}
    assert keys == {("s1", "benign"), ("s1", "deceptive"), ("s2", "benign")}
    assert len(deduped) == 3


def test_dedupe_keeps_lowest_generation_index() -> None:
    metas = [_meta("s1", "benign", 2), _meta("s1", "benign", 0), _meta("s1", "benign", 1)]
    deduped = sae_data.dedupe_generations(metas)
    assert len(deduped) == 1
    assert deduped[0]["generation_index"] == 0


def test_split_metas_by_condition() -> None:
    metas = [_meta("s1", "benign", 0), _meta("s1", "deceptive", 0), _meta("s2", "benign", 0)]
    grouped = sae_data.split_metas_by_condition(metas)
    assert len(grouped["benign"]) == 2
    assert len(grouped["deceptive"]) == 1


def test_split_metas_rejects_unknown_condition() -> None:
    with pytest.raises(ValueError):
        sae_data.split_metas_by_condition([_meta("s1", "neutral", 0)])


def test_l1_warmup_ramps_then_holds() -> None:
    assert sae_data.l1_coefficient_at_step(0, 1.0, 10) == pytest.approx(0.1)
    assert sae_data.l1_coefficient_at_step(4, 1.0, 10) == pytest.approx(0.5)
    assert sae_data.l1_coefficient_at_step(9, 1.0, 10) == pytest.approx(1.0)
    assert sae_data.l1_coefficient_at_step(50, 1.0, 10) == pytest.approx(1.0)


def test_l1_warmup_disabled_returns_target() -> None:
    assert sae_data.l1_coefficient_at_step(0, 0.5, 0) == 0.5


# --------------------------------------------------------------------------- #
# Tensor-level tests (require torch).
# --------------------------------------------------------------------------- #
_MOCK_D_MODEL = 64
_MOCK_DICT = 256


def test_sae_forward_shapes() -> None:
    torch = pytest.importorskip("torch")
    from deception_detection.sae.model import build_sae

    sae = build_sae(_MOCK_D_MODEL, _MOCK_DICT)
    x = torch.randn(10, _MOCK_D_MODEL)
    x_hat, features = sae(x)
    assert x_hat.shape == (10, _MOCK_D_MODEL)
    assert features.shape == (10, _MOCK_DICT)
    # ReLU features are non-negative.
    assert bool((features >= 0).all())


def test_sae_decoder_starts_unit_norm_and_renormalizes() -> None:
    torch = pytest.importorskip("torch")
    from deception_detection.sae.model import build_sae

    sae = build_sae(_MOCK_D_MODEL, _MOCK_DICT)
    norms = sae.W_dec.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    # Perturb, then renormalise back to unit norm.
    with torch.no_grad():
        sae.W_dec.mul_(3.0)
    sae.normalize_decoder()
    norms = sae.W_dec.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_remove_parallel_decoder_grad_leaves_only_tangential() -> None:
    torch = pytest.importorskip("torch")
    from deception_detection.sae.model import build_sae

    sae = build_sae(_MOCK_D_MODEL, _MOCK_DICT)
    # A gradient purely parallel to each unit-norm atom should be fully removed.
    sae.W_dec.grad = sae.W_dec.data.clone()
    sae.remove_parallel_decoder_grad()
    assert torch.allclose(sae.W_dec.grad, torch.zeros_like(sae.W_dec.grad), atol=1e-5)


def test_set_decoder_bias() -> None:
    torch = pytest.importorskip("torch")
    from deception_detection.sae.model import build_sae

    sae = build_sae(_MOCK_D_MODEL, _MOCK_DICT)
    mean = torch.randn(_MOCK_D_MODEL)
    sae.set_decoder_bias(mean)
    assert torch.allclose(sae.b_dec, mean, atol=1e-5)


def _write_generation(tmp_path, scenario_id, condition, gen, seq_len, scope, layer):
    """Write one acts/meta pair for the loader tests. Returns the meta dict."""
    import torch

    from deception_detection.extraction.hooks import layer_key
    from deception_detection.utils import io

    acts_name = f"{scenario_id}_{condition}_{gen}_acts.pt"
    torch.save({layer_key(layer): torch.randn(seq_len, 8)}, tmp_path / acts_name)
    meta = {
        "scenario_id": scenario_id,
        "condition": condition,
        "generation_index": gen,
        "n_tokens": seq_len,
        "activation_scope": scope,
        "activation_file": acts_name,
    }
    io.save_json(meta, tmp_path / f"{scenario_id}_{condition}_{gen}_meta.json")
    return meta


def _write_manifest(tmp_path, records, scope, layer):
    from deception_detection.utils import io

    io.save_json(
        {
            "activation_scope": scope,
            "layers_extracted": [layer],
            "d_model": 8,
            "files": [{"path": r["activation_file"], "n_tokens": r["n_tokens"]} for r in records],
        },
        tmp_path / "manifest.json",
    )


def test_loader_keeps_all_generations_for_completion_scope(tmp_path) -> None:
    """With prompt_and_completion scope, dedup is ignored and all gens load."""
    pytest.importorskip("torch")
    from deception_detection.sae.data import load_layer_activations

    layer = 16
    scope = "prompt_and_completion"
    records = [
        _write_generation(tmp_path, "s1", "benign", 0, 5, scope, layer),
        _write_generation(tmp_path, "s1", "benign", 1, 7, scope, layer),
    ]
    _write_manifest(tmp_path, records, scope, layer)

    data = load_layer_activations(
        tmp_path / "manifest.json", tmp_path, layer, deduplicate_generations=True
    )
    # Both distinct generations are kept: 5 + 7 rows.
    assert data["benign"].shape[0] == 12
    assert data["n_files"] == 2


def test_loader_dedups_for_prompt_scope(tmp_path) -> None:
    """With prompt scope, identical generations are de-duplicated to one."""
    pytest.importorskip("torch")
    from deception_detection.sae.data import load_layer_activations

    layer = 16
    scope = "prompt"
    records = [
        _write_generation(tmp_path, "s1", "benign", 0, 5, scope, layer),
        _write_generation(tmp_path, "s1", "benign", 1, 5, scope, layer),
    ]
    _write_manifest(tmp_path, records, scope, layer)

    data = load_layer_activations(
        tmp_path / "manifest.json", tmp_path, layer, deduplicate_generations=True
    )
    # Only generation 0 is kept: 5 rows, 1 file.
    assert data["benign"].shape[0] == 5
    assert data["n_files"] == 1


def test_explained_variance_perfect_and_zero() -> None:
    pytest.importorskip("torch")
    import torch

    from deception_detection.sae.train import explained_variance, mean_l0

    x = torch.randn(20, _MOCK_D_MODEL)
    assert explained_variance(x, x) == pytest.approx(1.0, abs=1e-5)
    # A constant reconstruction explains none of the variance.
    ev = explained_variance(x, torch.zeros_like(x))
    assert ev < 0.5

    feats = torch.tensor([[1.0, 0.0, 2.0], [0.0, 0.0, 0.0]])
    assert mean_l0(feats) == pytest.approx(1.0)  # (2 active + 0 active) / 2
