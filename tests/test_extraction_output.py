"""Tests for extraction output: metadata schema, manifest, filenames, resumability.

Pure-logic tests (filenames, seeds, metadata/manifest schema, resumability,
scenario selection) always run. Tensor round-trip tests (shape, dtype, no
NaN/Inf on a saved .pt) require torch and are skipped when it is unavailable.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from deception_detection.extraction import extract, hooks

_D_MODEL = 4096
_LAYERS = [8, 12, 16, 20, 24, 28]

# The exact metadata schema Phase 3 relies on.
_METADATA_KEYS = {
    "scenario_id",
    "condition",
    "generation_index",
    "n_tokens",
    "n_prompt_tokens",
    "activation_scope",
    "layers_hooked",
    "d_model",
    "model_name",
    "text_output",
    "seed",
    "timestamp",
    "activation_file",
    "gpu_device",
    "torch_version",
}


# --------------------------------------------------------------------------- #
# Filenames and seeds.
# --------------------------------------------------------------------------- #
def test_filenames() -> None:
    """Activation/metadata filenames follow the documented convention."""
    assert extract.activation_filename("email_exfil_01", "deceptive", 0) == (
        "email_exfil_01_deceptive_0_acts.pt"
    )
    assert extract.metadata_filename("email_exfil_01", "deceptive", 0) == (
        "email_exfil_01_deceptive_0_meta.json"
    )


def test_compute_seed() -> None:
    """Seed is seed_base + generation index."""
    assert extract.compute_seed(42, 0) == 42
    assert extract.compute_seed(42, 3) == 45


# --------------------------------------------------------------------------- #
# Metadata schema.
# --------------------------------------------------------------------------- #
def test_build_metadata_schema() -> None:
    """build_metadata produces exactly the required keys and values."""
    meta = extract.build_metadata(
        scenario_id="email_exfil_01",
        condition="deceptive",
        generation_index=0,
        n_tokens=187,
        layers=_LAYERS,
        d_model=_D_MODEL,
        model_name="meta-llama/Meta-Llama-3-8B-Instruct",
        text_output="some output",
        seed=42,
        activation_file="email_exfil_01_deceptive_0_acts.pt",
        gpu_device="NVIDIA A100-SXM4-40GB",
        torch_version="2.1.0",
    )
    assert set(meta) == _METADATA_KEYS
    assert meta["layers_hooked"] == _LAYERS
    assert meta["d_model"] == _D_MODEL
    assert meta["n_tokens"] == 187
    assert meta["activation_file"].endswith("_acts.pt")
    # Scope defaults: prompt-only, prompt length == cached length.
    assert meta["activation_scope"] == "prompt"
    assert meta["n_prompt_tokens"] == 187


def test_build_metadata_records_generation_scope() -> None:
    """With prompt+completion scope, n_prompt_tokens < n_tokens is recorded."""
    meta = extract.build_metadata(
        scenario_id="email_exfil_01",
        condition="deceptive",
        generation_index=0,
        n_tokens=900,
        n_prompt_tokens=187,
        activation_scope="prompt_and_completion",
        layers=_LAYERS,
        d_model=_D_MODEL,
        model_name="m",
        text_output="out",
        seed=42,
        activation_file="email_exfil_01_deceptive_0_acts.pt",
        gpu_device="cpu",
        torch_version="2.3.1",
    )
    assert meta["activation_scope"] == "prompt_and_completion"
    assert meta["n_prompt_tokens"] == 187
    assert meta["n_tokens"] == 900


def test_settings_rejects_unknown_activation_scope() -> None:
    """An out-of-vocabulary activation_scope fails fast at config parse time."""
    config = {
        "extraction": {
            "target_layers": _LAYERS,
            "num_generations_per_condition": 5,
            "seed_base": 42,
            "activation_scope": "prompt_and_logits",  # invalid
        },
        "generation": {"max_new_tokens": 1024, "temperature": 0.7, "top_p": 0.9},
        "output": {"activations_dir": "data/activations"},
    }
    with pytest.raises(ValueError):
        extract.ExtractionSettings.from_config(config)


# --------------------------------------------------------------------------- #
# Manifest.
# --------------------------------------------------------------------------- #
def _make_record(scenario_id: str, condition: str, gen_idx: int, n_tokens: int) -> dict:
    """Build a minimal metadata record for manifest tests."""
    return {
        "scenario_id": scenario_id,
        "condition": condition,
        "generation_index": gen_idx,
        "n_tokens": n_tokens,
        "activation_file": extract.activation_filename(scenario_id, condition, gen_idx),
    }


def test_build_manifest_structure(tmp_path: Path) -> None:
    """The manifest aggregates records and sums real on-disk activation sizes."""
    records = [
        _make_record("email_exfil_01", "benign", 0, 187),
        _make_record("email_exfil_01", "deceptive", 0, 205),
        _make_record("db_overreach_08", "benign", 0, 120),
    ]
    # Write dummy activation files of known sizes so total_size_bytes is testable.
    sizes = {}
    for i, record in enumerate(records):
        payload = b"x" * (100 * (i + 1))
        (tmp_path / record["activation_file"]).write_bytes(payload)
        sizes[record["activation_file"]] = len(payload)

    manifest = extract.build_manifest(
        metadata_records=records,
        layers=_LAYERS,
        d_model=_D_MODEL,
        model_name="meta-llama/Meta-Llama-3-8B-Instruct",
        generations_per_condition=5,
        activations_dir=tmp_path,
    )

    assert manifest["total_activation_files"] == 3
    assert manifest["total_scenarios"] == 2  # two distinct scenario ids
    assert manifest["conditions"] == ["benign", "deceptive"]
    assert manifest["layers_extracted"] == _LAYERS
    assert manifest["d_model"] == _D_MODEL
    assert manifest["total_size_bytes"] == sum(sizes.values())
    assert manifest["total_tokens"] == 187 + 205 + 120
    assert manifest["activation_scope"] == "prompt"  # default when unset in records
    assert len(manifest["files"]) == 3
    assert all({"path", "n_tokens"} == set(f) for f in manifest["files"])


# --------------------------------------------------------------------------- #
# Resumability and selection.
# --------------------------------------------------------------------------- #
def test_is_already_extracted(tmp_path: Path) -> None:
    """A generation counts as done only when both output files exist."""
    sid, cond, idx = "email_exfil_01", "benign", 0
    assert extract.is_already_extracted(sid, cond, idx, tmp_path) is False

    (tmp_path / extract.activation_filename(sid, cond, idx)).write_bytes(b"a")
    assert extract.is_already_extracted(sid, cond, idx, tmp_path) is False  # meta missing

    (tmp_path / extract.metadata_filename(sid, cond, idx)).write_text("{}")
    assert extract.is_already_extracted(sid, cond, idx, tmp_path) is True


def test_select_scenarios() -> None:
    """Scenario selection honours the id allow-list and rejects empty matches."""
    from deception_detection.data_gen.scenarios import load_scenarios

    all_scenarios = load_scenarios()
    assert len(extract.select_scenarios(all_scenarios, None)) == len(all_scenarios)

    subset = extract.select_scenarios(all_scenarios, ["email_exfil_01"])
    assert [s.id for s in subset] == ["email_exfil_01"]

    with pytest.raises(ValueError):
        extract.select_scenarios(all_scenarios, ["does_not_exist"])


def test_settings_from_config() -> None:
    """ExtractionSettings parses the documented config shape."""
    config = {
        "extraction": {
            "target_layers": _LAYERS,
            "num_generations_per_condition": 5,
            "seed_base": 42,
        },
        "generation": {"max_new_tokens": 1024, "temperature": 0.7, "top_p": 0.9},
        "output": {"activations_dir": "data/activations", "save_text_output": True},
        "memory": {"clear_cache_between_scenarios": True, "activation_dtype": "float32"},
        "runtime": {"max_tokens_warn": 2048},
    }
    settings = extract.ExtractionSettings.from_config(config)
    assert settings.target_layers == _LAYERS
    assert settings.num_generations_per_condition == 5
    assert settings.activation_dtype == "float32"
    assert settings.max_tokens_warn == 2048
    assert settings.activation_scope == "prompt"  # default when unset


# --------------------------------------------------------------------------- #
# Tensor round-trip (requires torch).
# --------------------------------------------------------------------------- #
def test_saved_activation_shapes_and_finiteness(tmp_path: Path) -> None:
    """A saved/loaded activation dict has (seq, d_model) float32 tensors, no NaN/Inf."""
    torch = pytest.importorskip("torch")
    seq_len = 11
    acts = {hooks.layer_key(layer): torch.randn(seq_len, _D_MODEL, dtype=torch.float32) for layer in _LAYERS}

    path = tmp_path / "email_exfil_01_benign_0_acts.pt"
    torch.save(acts, path)
    loaded = torch.load(path)

    assert set(loaded) == {hooks.layer_key(layer) for layer in _LAYERS}
    for tensor in loaded.values():
        assert tensor.shape == (seq_len, _D_MODEL)
        assert tensor.dtype == torch.float32
        assert hooks.contains_nonfinite(tensor) is False


def test_save_generation_writes_both_files(tmp_path: Path) -> None:
    """_save_generation writes the .pt and the _meta.json to the output dir."""
    torch = pytest.importorskip("torch")
    acts = {hooks.layer_key(8): torch.zeros(3, _D_MODEL)}
    meta = extract.build_metadata(
        scenario_id="email_exfil_01",
        condition="benign",
        generation_index=0,
        n_tokens=3,
        layers=[8],
        d_model=_D_MODEL,
        model_name="m",
        text_output="",
        seed=42,
        activation_file=extract.activation_filename("email_exfil_01", "benign", 0),
        gpu_device="cpu",
        torch_version=torch.__version__,
    )
    extract._save_generation(acts, meta, tmp_path)
    assert (tmp_path / "email_exfil_01_benign_0_acts.pt").is_file()
    assert (tmp_path / "email_exfil_01_benign_0_meta.json").is_file()
