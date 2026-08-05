"""Tests for the Phase 2 model loader's device/dtype resolution helpers.

These are pure-logic paths (string/int in, string/int out) that do not
require a GPU to exercise, matching this repo's convention of testing
config-resolution logic independently of the heavy model-loading call.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from deception_detection.extraction.model_loader import (  # noqa: E402
    resolve_device,
    resolve_dtype_name,
    resolve_n_devices,
)


def test_resolve_device_passes_through_cpu() -> None:
    assert resolve_device("cpu") == "cpu"


def test_resolve_device_falls_back_without_cuda() -> None:
    if torch.cuda.is_available():
        pytest.skip("CUDA is available on this machine; fallback path not exercised.")
    assert resolve_device("cuda") == "cpu"


def test_resolve_n_devices_cpu_is_always_one() -> None:
    assert resolve_n_devices("auto", "cpu") == 1
    assert resolve_n_devices(4, "cpu") == 1


def test_resolve_n_devices_auto_without_cuda_is_one() -> None:
    if torch.cuda.is_available():
        pytest.skip("CUDA is available on this machine; CPU-only path not exercised.")
    assert resolve_n_devices("auto", "cuda") == 1


def test_resolve_dtype_name_explicit_passthrough() -> None:
    assert resolve_dtype_name("float16", n_devices=1) == "float16"
    assert resolve_dtype_name("bfloat16", n_devices=2) == "bfloat16"


def test_resolve_dtype_name_auto_without_cuda_is_float32() -> None:
    if torch.cuda.is_available():
        pytest.skip("CUDA is available on this machine; CPU-only path not exercised.")
    assert resolve_dtype_name("auto", n_devices=1) == "float32"
