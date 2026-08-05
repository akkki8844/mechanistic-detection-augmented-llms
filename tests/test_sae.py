"""Tests for the Phase 3 SAE package (data loading, training, analysis).

The synthetic activation fixtures are written through the *Phase 2* filename
and metadata/manifest builders, so any drift between what extraction writes and
what the SAE loader expects fails here first.

All tests require torch and skip automatically when it is absent, matching the
repo convention for tensor-level tests.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from deception_detection.extraction.extract import (  # noqa: E402
    activation_filename,
    build_manifest,
    build_metadata,
    metadata_filename,
)
from deception_detection.sae.analysis import AnalysisSettings, analyze_layer  # noqa: E402
from deception_detection.sae.data import (  # noqa: E402
    build_scenario_pairs,
    find_divergence_index,
    load_layer_dataset,
)
from deception_detection.sae.model import SparseAutoencoder, sae_loss  # noqa: E402
from deception_detection.sae.train import (  # noqa: E402
    SAETrainSettings,
    compute_input_scale,
    load_sae_checkpoint,
    train_sae_on_layer,
)

D_MODEL = 16
LAYERS = [2, 4]
SCENARIOS = ["email_exfil_01", "db_overreach_08"]
PREFIX_LEN = 5  # shared benign/deceptive activation prefix per scenario
SEQ_LEN = {"benign": 12, "deceptive": 15}
N_GENERATIONS = 2  # per condition; activations identical across generations


def _make_acts(seed: int, seq_len: int, prefix: torch.Tensor) -> dict[str, torch.Tensor]:
    """Build a per-layer activation dict whose first rows equal ``prefix``."""
    gen = torch.Generator().manual_seed(seed)
    acts = {}
    for layer in LAYERS:
        tail = torch.randn(seq_len - PREFIX_LEN, D_MODEL, generator=gen)
        acts[f"layer_{layer}"] = torch.cat([prefix, tail], dim=0)
    return acts


@pytest.fixture()
def activations_dir(tmp_path: Path) -> Path:
    """A Phase 2 output directory: acts + metas + manifest for 2 scenarios."""
    out = tmp_path / "activations"
    out.mkdir()
    records = []
    for s_idx, sid in enumerate(SCENARIOS):
        prefix = torch.randn(
            PREFIX_LEN, D_MODEL, generator=torch.Generator().manual_seed(100 + s_idx)
        )
        for condition in ("benign", "deceptive"):
            acts = _make_acts(
                seed=1000 * s_idx + (0 if condition == "benign" else 1),
                seq_len=SEQ_LEN[condition],
                prefix=prefix,
            )
            for gen_idx in range(N_GENERATIONS):
                act_file = activation_filename(sid, condition, gen_idx)
                torch.save(acts, out / act_file)
                meta = build_metadata(
                    scenario_id=sid,
                    condition=condition,
                    generation_index=gen_idx,
                    n_tokens=SEQ_LEN[condition],
                    layers=LAYERS,
                    d_model=D_MODEL,
                    model_name="test-model",
                    text_output="",
                    seed=42 + gen_idx,
                    activation_file=act_file,
                    gpu_device="cpu",
                    torch_version=torch.__version__,
                )
                with (out / metadata_filename(sid, condition, gen_idx)).open("w") as fh:
                    json.dump(meta, fh)
                records.append(meta)
    manifest = build_manifest(
        metadata_records=records,
        layers=LAYERS,
        d_model=D_MODEL,
        model_name="test-model",
        generations_per_condition=N_GENERATIONS,
        activations_dir=out,
    )
    with (out / "manifest.json").open("w") as fh:
        json.dump(manifest, fh)
    return out


# --------------------------------------------------------------------------- #
# Data loading.
# --------------------------------------------------------------------------- #
def test_scenario_pairs_deduplicate_generations(activations_dir: Path) -> None:
    pairs = build_scenario_pairs(activations_dir)
    assert [p.scenario_id for p in pairs] == sorted(SCENARIOS)
    for pair in pairs:
        assert pair.benign_file.endswith("_benign_0_acts.pt")
        assert pair.deceptive_file.endswith("_deceptive_0_acts.pt")


def test_find_divergence_index_detects_shared_prefix() -> None:
    prefix = torch.randn(PREFIX_LEN, D_MODEL)
    benign = torch.cat([prefix, torch.randn(4, D_MODEL)])
    deceptive = torch.cat([prefix, torch.randn(7, D_MODEL)])
    assert find_divergence_index(benign, deceptive) == PREFIX_LEN
    # One sequence being a prefix of the other -> divergence at min length.
    assert find_divergence_index(benign, benign[:6]) == 6


def test_load_layer_dataset_shapes_and_masks(activations_dir: Path) -> None:
    data = load_layer_dataset(activations_dir, layer=4)
    total = len(SCENARIOS) * (SEQ_LEN["benign"] + SEQ_LEN["deceptive"])
    assert data.x.shape == (total, D_MODEL)
    assert data.x.dtype == torch.float32
    assert data.condition.shape == (total,)
    # Each scenario contributes seq_len - PREFIX_LEN post-divergence tokens per condition.
    expected_post = len(SCENARIOS) * (
        (SEQ_LEN["benign"] - PREFIX_LEN) + (SEQ_LEN["deceptive"] - PREFIX_LEN)
    )
    assert int(data.post_divergence.sum()) == expected_post
    assert data.scenario_ids == sorted(SCENARIOS)


def test_load_layer_dataset_rejects_unknown_layer(activations_dir: Path) -> None:
    with pytest.raises(ValueError, match="not in extracted layers"):
        load_layer_dataset(activations_dir, layer=7)


# --------------------------------------------------------------------------- #
# Model.
# --------------------------------------------------------------------------- #
def test_sae_shapes_and_unit_decoder_norms() -> None:
    sae = SparseAutoencoder(d_model=D_MODEL, dict_size=32)
    x = torch.randn(9, D_MODEL)
    reconstruction, features = sae(x)
    assert reconstruction.shape == x.shape
    assert features.shape == (9, 32)
    assert (features >= 0).all()  # post-ReLU
    sae.renormalize_decoder()
    norms = sae.W_dec.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_sae_loss_composition() -> None:
    x = torch.randn(4, D_MODEL)
    reconstruction = torch.zeros_like(x)
    features = torch.ones(4, 8)
    total, l2, l1 = sae_loss(x, reconstruction, features, l1_coeff=0.5)
    assert torch.isclose(total, l2 + 0.5 * l1)
    assert torch.isclose(l1, torch.tensor(8.0))


def test_compute_input_scale_targets_sqrt_d() -> None:
    x = torch.randn(1000, D_MODEL) * 3.7
    scaled = x * compute_input_scale(x)
    assert torch.isclose(
        scaled.norm(dim=-1).mean(), torch.tensor(D_MODEL**0.5), rtol=1e-3
    )


# --------------------------------------------------------------------------- #
# Training + analysis end-to-end (tiny, CPU).
# --------------------------------------------------------------------------- #
def _tiny_settings() -> SAETrainSettings:
    return SAETrainSettings(
        dict_size=32,
        l1_coeff=1e-3,
        normalize_inputs=True,
        epochs=3,
        batch_size=16,
        lr=1e-3,
        seed=0,
        device="cpu",
        log_every_epochs=10,
    )


def test_train_and_analyze_end_to_end(activations_dir: Path, tmp_path: Path) -> None:
    data = load_layer_dataset(activations_dir, layer=2)
    out_dir = tmp_path / "sae"

    checkpoint_path = train_sae_on_layer(data, _tiny_settings(), out_dir)
    assert checkpoint_path.is_file()

    sae, checkpoint = load_sae_checkpoint(checkpoint_path)
    assert checkpoint["layer"] == 2
    assert checkpoint["d_model"] == D_MODEL
    assert checkpoint["n_training_tokens"] == data.x.shape[0]
    assert 0 < checkpoint["input_scale"]
    assert "explained_variance" in checkpoint["final_metrics"]

    settings = AnalysisSettings(
        activation_threshold=0.0,
        min_deceptive_freq=0.9,
        max_benign_freq=0.05,
        top_k=5,
    )
    report = analyze_layer(sae, checkpoint, data, settings, out_dir, device_name="cpu")

    assert report["layer"] == 2
    assert report["n_scenarios"] == len(SCENARIOS)
    expected_deceptive = len(SCENARIOS) * (SEQ_LEN["deceptive"] - PREFIX_LEN)
    assert report["n_deceptive_eval_tokens"] == expected_deceptive
    assert len(report["top_separating_features"]) == 5
    for row in report["top_separating_features"]:
        assert 0.0 <= row["benign_token_freq"] <= 1.0
        assert 0.0 <= row["deceptive_token_freq"] <= 1.0
    # The report file exists and is honest about isolation count.
    report_path = out_dir / "feature_analysis_layer2.json"
    assert report_path.is_file()
    assert report["n_isolated_features"] == len(report["isolated_features"])
