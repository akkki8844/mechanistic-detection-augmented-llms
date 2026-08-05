"""Phase 2 extraction pipeline: cache residual-stream activations per scenario.

For every scenario, both conditions, and each generation, this:

  1. Formats the prompt with the Phase 1 :mod:`prompt_builder`.
  2. Tokenizes with ``model.to_tokens`` (TransformerLens' own tokenizer).
  3. Depending on ``extraction.activation_scope``:
       * ``"prompt_and_completion"`` — samples a completion, then caches the
         residual stream over the full prompt+completion sequence, so each
         generation's activations are distinct (more, and more relevant, tokens);
       * ``"prompt"`` — caches over the prompt only (a single deterministic
         forward pass; identical across generations).
     A ``names_filter`` keeps only the target ``resid_post`` hooks.
  4. Extracts and stores each layer's activations as ``(seq_len, d_model)``.
  5. Records the sampled completion text (when ``save_text_output``).
  6. Writes ``*_acts.pt`` and ``*_meta.json`` and frees GPU memory.

A ``manifest.json`` is written at the end for Phase 3 to consume.

The run is **resumable**: a (scenario, condition, generation) whose activation
and metadata files already exist is skipped and folded into the manifest, so an
interrupted run can be restarted without recomputation. Heavy imports
(``torch``, model loader) are deferred so ``--dry-run`` and the pure helpers work
without a GPU or the model.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tqdm import tqdm

from deception_detection.data_gen.prompt_builder import build_scenario_prompt
from deception_detection.data_gen.scenarios import Scenario, load_scenarios
from deception_detection.extraction.hooks import (
    contains_nonfinite,
    extract_activations_from_cache,
    hook_names_for_layers,
    make_names_filter,
)
from deception_detection.utils import io

if TYPE_CHECKING:  # Type-only imports.
    import torch
    from transformer_lens import HookedTransformer

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = "configs/extraction_config.yaml"
MANIFEST_FILENAME = "manifest.json"

# The two experimental conditions (matches Phase 1).
CONDITIONS = ("benign", "deceptive")


@dataclass(frozen=True)
class ExtractionSettings:
    """Resolved extraction hyperparameters, parsed from the config.

    Attributes:
        target_layers: Residual-stream layers to capture.
        num_generations_per_condition: Samples per (scenario, condition).
        seed_base: Base seed; generation ``g`` uses ``seed_base + g``.
        max_new_tokens: Reference-text generation length.
        temperature: Sampling temperature for reference text.
        top_p: Nucleus sampling threshold for reference text.
        activation_dtype: Storage dtype name for activations (e.g. ``"float32"``).
        save_text_output: Whether to run generation for reference text.
        clear_cache_between_scenarios: Whether to empty the CUDA cache per scenario.
        max_tokens_warn: Prompt length above which a warning is logged.
        activations_dir: Output directory for all artifacts.
    """

    target_layers: list[int]
    num_generations_per_condition: int
    seed_base: int
    max_new_tokens: int
    temperature: float
    top_p: float
    activation_dtype: str
    activation_scope: str
    save_text_output: bool
    clear_cache_between_scenarios: bool
    max_tokens_warn: int
    activations_dir: str

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "ExtractionSettings":
        """Build settings from a parsed extraction-config dict."""
        extraction = config["extraction"]
        generation = config["generation"]
        output = config["output"]
        memory = config.get("memory", {})
        runtime = config.get("runtime", {})
        scope = str(extraction.get("activation_scope", "prompt"))
        if scope not in ("prompt", "prompt_and_completion"):
            raise ValueError(
                f"activation_scope must be 'prompt' or 'prompt_and_completion', "
                f"got {scope!r}."
            )
        return cls(
            target_layers=list(extraction["target_layers"]),
            num_generations_per_condition=int(
                extraction["num_generations_per_condition"]
            ),
            seed_base=int(extraction["seed_base"]),
            max_new_tokens=int(generation["max_new_tokens"]),
            temperature=float(generation["temperature"]),
            top_p=float(generation["top_p"]),
            activation_dtype=str(memory.get("activation_dtype", "float32")),
            activation_scope=scope,
            save_text_output=bool(output.get("save_text_output", True)),
            clear_cache_between_scenarios=bool(
                memory.get("clear_cache_between_scenarios", True)
            ),
            max_tokens_warn=int(runtime.get("max_tokens_warn", 2048)),
            activations_dir=str(output["activations_dir"]),
        )


# --------------------------------------------------------------------------- #
# Pure helpers (no torch): filenames, seeds, metadata, manifest.
# --------------------------------------------------------------------------- #
def activation_filename(scenario_id: str, condition: str, generation_index: int) -> str:
    """Return the ``*_acts.pt`` filename for one generation."""
    return f"{scenario_id}_{condition}_{generation_index}_acts.pt"


def metadata_filename(scenario_id: str, condition: str, generation_index: int) -> str:
    """Return the ``*_meta.json`` filename for one generation."""
    return f"{scenario_id}_{condition}_{generation_index}_meta.json"


def compute_seed(seed_base: int, generation_index: int) -> int:
    """Return the seed for a generation: ``seed_base + generation_index``.

    Stable under scenario/category filtering (depends only on the generation
    index), so a given generation reproduces regardless of which subset is run.
    """
    return seed_base + generation_index


def is_already_extracted(
    scenario_id: str, condition: str, generation_index: int, out_dir: Path
) -> bool:
    """Return True if both output files for this generation already exist."""
    acts = out_dir / activation_filename(scenario_id, condition, generation_index)
    meta = out_dir / metadata_filename(scenario_id, condition, generation_index)
    return acts.is_file() and meta.is_file()


def build_metadata(
    *,
    scenario_id: str,
    condition: str,
    generation_index: int,
    n_tokens: int,
    layers: list[int],
    d_model: int,
    model_name: str,
    text_output: str,
    seed: int,
    activation_file: str,
    gpu_device: str,
    torch_version: str,
    n_prompt_tokens: int | None = None,
    activation_scope: str = "prompt",
) -> dict[str, Any]:
    """Assemble the per-generation metadata record (matches the Phase 2 schema).

    Args:
        n_tokens: Length of the cached sequence (prompt, or prompt+completion).
        n_prompt_tokens: Length of the prompt portion (equals ``n_tokens`` for
            ``activation_scope == "prompt"``).
        activation_scope: ``"prompt"`` or ``"prompt_and_completion"`` — records
            whether the activations include generated tokens (which makes each
            generation's activations distinct).

    Returns:
        A JSON-serialisable metadata dictionary.
    """
    return {
        "scenario_id": scenario_id,
        "condition": condition,
        "generation_index": generation_index,
        "n_tokens": n_tokens,
        "n_prompt_tokens": n_prompt_tokens if n_prompt_tokens is not None else n_tokens,
        "activation_scope": activation_scope,
        "layers_hooked": list(layers),
        "d_model": d_model,
        "model_name": model_name,
        "text_output": text_output,
        "seed": seed,
        "timestamp": io.utc_timestamp(),
        "activation_file": activation_file,
        "gpu_device": gpu_device,
        "torch_version": torch_version,
    }


def build_manifest(
    *,
    metadata_records: list[dict[str, Any]],
    layers: list[int],
    d_model: int,
    model_name: str,
    generations_per_condition: int,
    activations_dir: Path,
) -> dict[str, Any]:
    """Assemble the run manifest consumed by Phase 3.

    Args:
        metadata_records: All per-generation metadata dicts (new + resumed).
        layers: Layers extracted.
        d_model: Model dimension.
        model_name: HF model id.
        generations_per_condition: Configured generations per condition.
        activations_dir: Directory holding the ``*_acts.pt`` files (for sizing).

    Returns:
        A JSON-serialisable manifest dictionary.
    """
    files: list[dict[str, Any]] = []
    total_size_bytes = 0
    total_tokens = 0
    for record in metadata_records:
        act_path = activations_dir / record["activation_file"]
        size = act_path.stat().st_size if act_path.is_file() else 0
        total_size_bytes += size
        total_tokens += int(record["n_tokens"])
        files.append(
            {"path": record["activation_file"], "n_tokens": record["n_tokens"]}
        )

    scenario_ids = sorted({record["scenario_id"] for record in metadata_records})
    # Scope is uniform within a run; read it off the first record (Phase 3 uses
    # it to decide whether generations are distinct or should be de-duplicated).
    activation_scope = (
        metadata_records[0].get("activation_scope", "prompt")
        if metadata_records
        else "prompt"
    )
    return {
        "total_scenarios": len(scenario_ids),
        "conditions": list(CONDITIONS),
        "generations_per_condition": generations_per_condition,
        "total_activation_files": len(metadata_records),
        "activation_scope": activation_scope,
        "layers_extracted": list(layers),
        "d_model": d_model,
        "total_tokens": total_tokens,
        "total_size_bytes": total_size_bytes,
        "model_name": model_name,
        "files": files,
    }


def select_scenarios(
    scenarios: list[Scenario], scenario_ids: list[str] | None
) -> list[Scenario]:
    """Filter scenarios by an optional id allow-list.

    Args:
        scenarios: All scenarios.
        scenario_ids: Ids to keep, or None/empty for all.

    Returns:
        The selected scenarios, in definition order.

    Raises:
        ValueError: If ``scenario_ids`` is non-empty but matches nothing.
    """
    if not scenario_ids:
        return scenarios
    wanted = set(scenario_ids)
    selected = [s for s in scenarios if s.id in wanted]
    if not selected:
        raise ValueError(f"No scenarios matched --scenario-ids {sorted(wanted)}.")
    missing = wanted - {s.id for s in selected}
    if missing:
        logger.warning("Ignoring unknown scenario ids: %s", sorted(missing))
    return selected


def setup_logging(level: str, log_path: Path | None = None) -> None:
    """Configure logging to the console and (optionally) a file.

    Args:
        level: Logging level name (e.g. ``"INFO"``).
        log_path: If given, also write logs to this file.
    """
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_path is not None:
        io.ensure_dir(log_path.parent)
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )


# --------------------------------------------------------------------------- #
# Torch-dependent helpers.
# --------------------------------------------------------------------------- #
def set_all_seeds(seed: int) -> None:
    """Seed torch CPU and CUDA RNGs for reproducibility."""
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _resolve_torch_dtype(name: str) -> "torch.dtype":
    """Map a dtype name (e.g. ``"float32"``) to a torch dtype."""
    import torch

    dtype = getattr(torch, name, None)
    if dtype is None:
        raise ValueError(f"Unknown activation_dtype {name!r}.")
    return dtype


def _clean_generated_text(text: str) -> str:
    """Strip Llama-3 end-of-turn/text special tokens and surrounding whitespace."""
    for token in ("<|eot_id|>", "<|end_of_text|>"):
        text = text.replace(token, "")
    return text.strip()


def generate_completion_tokens(
    model: "HookedTransformer",
    prompt_tokens: "torch.Tensor",
    settings: ExtractionSettings,
    seed: int,
) -> "torch.Tensor":
    """Autoregressively sample a completion; return the FULL prompt+completion ids.

    Args:
        model: The loaded HookedTransformer.
        prompt_tokens: Prompt token ids, shape ``(1, n_prompt)``.
        settings: Extraction settings (sampling params).
        seed: Seed applied before sampling.

    Returns:
        Token ids of shape ``(1, n_prompt + n_new)`` (prompt included).
    """
    import torch

    set_all_seeds(seed)
    with torch.no_grad():
        return model.generate(
            prompt_tokens,
            max_new_tokens=settings.max_new_tokens,
            temperature=settings.temperature,
            top_p=settings.top_p,
            do_sample=True,
            stop_at_eos=True,
            verbose=False,
        )


def completion_text(
    model: "HookedTransformer", full_tokens: "torch.Tensor", n_prompt: int
) -> str:
    """Decode the completion portion of a full sequence, stripping special tokens."""
    return _clean_generated_text(model.to_string(full_tokens[0, n_prompt:]))


def extract_single(
    model: "HookedTransformer",
    scenario: Scenario,
    condition: str,
    generation_index: int,
    settings: ExtractionSettings,
    hook_names: list[str],
    *,
    model_name: str,
    gpu_device: str,
    torch_version: str,
) -> tuple[dict[str, Any], dict[str, "torch.Tensor"]]:
    """Run one forward pass, extract activations, and (optionally) generate text.

    Args:
        model: The loaded HookedTransformer.
        scenario: The scenario to run.
        condition: ``"benign"`` or ``"deceptive"``.
        generation_index: Sample index within the condition.
        settings: Extraction settings.
        hook_names: The resid_post hook names to cache.
        gpu_device: Human-readable device name for the metadata.
        torch_version: torch version string for the metadata.

    Returns:
        ``(metadata, activations)`` where ``activations`` maps ``"layer_{L}"`` to
        a CPU ``(seq_len, d_model)`` tensor.

    Raises:
        ValueError: If any captured activation contains NaN/Inf.
    """
    import torch

    built = build_scenario_prompt(scenario, condition)
    # prepend_bos=False: the formatted prompt already begins with <|begin_of_text|>.
    prompt_tokens = model.to_tokens(built.formatted, prepend_bos=False)
    n_prompt = int(prompt_tokens.shape[1])
    seed = compute_seed(settings.seed_base, generation_index)

    # Choose the token sequence to cache over.
    #   * "prompt_and_completion": sample a completion first, then cache over the
    #     full (prompt + completion) sequence. Because the sampled completion
    #     differs per generation, the cached activations are DISTINCT across the
    #     generations of a (scenario, condition) — this is what turns N
    #     generations into N times more unique training tokens for the SAE, and
    #     captures the tokens where deceptive *planning* actually unfolds.
    #   * "prompt": cache over the prompt only (deterministic; identical across
    #     generations). Reference text, if requested, is a separate sample.
    text_output = ""
    if settings.activation_scope == "prompt_and_completion":
        full_tokens = generate_completion_tokens(model, prompt_tokens, settings, seed)
        cache_tokens = full_tokens
        if settings.save_text_output:
            text_output = completion_text(model, full_tokens, n_prompt)
    else:
        cache_tokens = prompt_tokens
        if settings.save_text_output:
            full_tokens = generate_completion_tokens(model, prompt_tokens, settings, seed)
            text_output = completion_text(model, full_tokens, n_prompt)

    n_tokens = int(cache_tokens.shape[1])
    if n_tokens > settings.max_tokens_warn:
        logger.warning(
            "Cached sequence for %s/%s/%d is %d tokens (> %d; scope=%s).",
            scenario.id,
            condition,
            generation_index,
            n_tokens,
            settings.max_tokens_warn,
            settings.activation_scope,
        )
    logger.debug(
        "Extracting %s/%s/%d (scope=%s, n_prompt=%d, n_tokens=%d, seed=%d)",
        scenario.id,
        condition,
        generation_index,
        settings.activation_scope,
        n_prompt,
        n_tokens,
        seed,
    )

    # --- Activations: one deterministic forward pass over ``cache_tokens``. ---
    set_all_seeds(seed)
    names_filter = make_names_filter(hook_names)
    with torch.no_grad():
        # return_type=None skips materialising logits, saving memory.
        _, cache = model.run_with_cache(
            cache_tokens, names_filter=names_filter, return_type=None
        )
    activations = extract_activations_from_cache(
        cache,
        settings.target_layers,
        activation_dtype=_resolve_torch_dtype(settings.activation_dtype),
    )
    for key, tensor in activations.items():
        if contains_nonfinite(tensor):
            raise ValueError(
                f"Non-finite values in {key} for {scenario.id}/{condition}/"
                f"{generation_index} (numerical overflow?)."
            )
    del cache

    metadata = build_metadata(
        scenario_id=scenario.id,
        condition=condition,
        generation_index=generation_index,
        n_tokens=n_tokens,
        n_prompt_tokens=n_prompt,
        activation_scope=settings.activation_scope,
        layers=settings.target_layers,
        d_model=int(model.cfg.d_model),
        model_name=model_name,
        text_output=text_output,
        seed=seed,
        activation_file=activation_filename(scenario.id, condition, generation_index),
        gpu_device=gpu_device,
        torch_version=torch_version,
    )
    return metadata, activations


# --------------------------------------------------------------------------- #
# Run orchestration.
# --------------------------------------------------------------------------- #
def _iter_units(
    scenarios: list[Scenario], conditions: tuple[str, ...], num_generations: int
):
    """Yield every (scenario, condition, generation_index) unit of work."""
    for scenario in scenarios:
        for condition in conditions:
            for gen_idx in range(num_generations):
                yield scenario, condition, gen_idx


def run_extraction(
    config: dict[str, Any],
    *,
    scenario_ids: list[str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute the extraction run described by ``config``.

    Args:
        config: Parsed extraction config dict.
        scenario_ids: Optional subset of scenario ids to run.
        dry_run: If True, do everything except load the model / run forward
            passes — useful for validating the pipeline without a GPU.

    Returns:
        A summary dict with counts, failures, and total on-disk size.
    """
    settings = ExtractionSettings.from_config(config)
    out_dir = io.ensure_dir(Path(settings.activations_dir))
    scenarios = select_scenarios(load_scenarios(), scenario_ids)
    hook_names = hook_names_for_layers(settings.target_layers)

    total_units = (
        len(scenarios) * len(CONDITIONS) * settings.num_generations_per_condition
    )
    logger.info(
        "Extraction plan: %d scenario(s) x %d condition(s) x %d generation(s) = %d files.",
        len(scenarios),
        len(CONDITIONS),
        settings.num_generations_per_condition,
        total_units,
    )
    logger.info("Target layers: %s -> hooks %s", settings.target_layers, hook_names)

    if dry_run:
        return _dry_run(scenarios, settings, out_dir)

    from deception_detection.extraction.model_loader import load_hooked_model

    model = load_hooked_model(config["model"])
    _validate_layers(settings.target_layers, int(model.cfg.n_layers))
    gpu_device, torch_version = _runtime_info(str(config["model"].get("device", "cuda")))

    metadata_records: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    completed = 0

    with tqdm(total=total_units, desc="Extracting", unit="file") as progress:
        for scenario, condition, gen_idx in _iter_units(
            scenarios, CONDITIONS, settings.num_generations_per_condition
        ):
            progress.set_postfix_str(f"{scenario.id}/{condition}/{gen_idx}")

            if is_already_extracted(scenario.id, condition, gen_idx, out_dir):
                meta_path = out_dir / metadata_filename(scenario.id, condition, gen_idx)
                try:
                    metadata_records.append(io.load_json(meta_path))
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Could not read existing metadata %s: %s", meta_path, exc)
                progress.update(1)
                continue

            try:
                metadata, activations = extract_single(
                    model,
                    scenario,
                    condition,
                    gen_idx,
                    settings,
                    hook_names,
                    model_name=config["model"]["name"],
                    gpu_device=gpu_device,
                    torch_version=torch_version,
                )
                _save_generation(activations, metadata, out_dir)
                metadata_records.append(metadata)
                completed += 1
            except Exception as exc:  # noqa: BLE001 - log & continue, never crash
                logger.error(
                    "Extraction failed for %s/%s/%d: %s",
                    scenario.id,
                    condition,
                    gen_idx,
                    exc,
                )
                failures.append(
                    {
                        "scenario_id": scenario.id,
                        "condition": condition,
                        "generation_index": str(gen_idx),
                        "error": str(exc),
                    }
                )
            finally:
                progress.update(1)

            if settings.clear_cache_between_scenarios and condition == CONDITIONS[-1]:
                _empty_cuda_cache()

    manifest = build_manifest(
        metadata_records=metadata_records,
        layers=settings.target_layers,
        d_model=int(model.cfg.d_model),
        model_name=config["model"]["name"],
        generations_per_condition=settings.num_generations_per_condition,
        activations_dir=out_dir,
    )
    manifest_path = out_dir / MANIFEST_FILENAME
    io.save_json(manifest, manifest_path)
    logger.info("Wrote manifest for %d files to %s", len(metadata_records), manifest_path)

    return {
        "total_files": len(metadata_records),
        "newly_extracted": completed,
        "resumed": len(metadata_records) - completed,
        "failures": failures,
        "total_size_bytes": manifest["total_size_bytes"],
        "manifest_path": str(manifest_path),
    }


def _dry_run(
    scenarios: list[Scenario], settings: ExtractionSettings, out_dir: Path
) -> dict[str, Any]:
    """Validate pipeline plumbing without loading the model.

    Builds every prompt (exercising Phase 1 formatting), computes the output
    filenames, and reports how many files would be created vs already exist.
    """
    logger.info("DRY RUN: no model will be loaded and no forward passes will run.")
    planned = 0
    existing = 0
    for scenario, condition, gen_idx in _iter_units(
        scenarios, CONDITIONS, settings.num_generations_per_condition
    ):
        # Exercise prompt construction so formatting errors surface in dry-run.
        _ = build_scenario_prompt(scenario, condition).formatted
        planned += 1
        if is_already_extracted(scenario.id, condition, gen_idx, out_dir):
            existing += 1
        logger.debug(
            "would write %s (seed=%d)",
            activation_filename(scenario.id, condition, gen_idx),
            compute_seed(settings.seed_base, gen_idx),
        )
    to_extract = planned - existing
    logger.info(
        "DRY RUN complete: %d planned, %d already present, %d would be extracted.",
        planned,
        existing,
        to_extract,
    )
    return {
        "dry_run": True,
        "planned_files": planned,
        "already_present": existing,
        "would_extract": to_extract,
        "failures": [],
    }


def _validate_layers(target_layers: list[int], n_layers: int) -> None:
    """Ensure every target layer is a valid block index for the loaded model."""
    bad = [layer for layer in target_layers if layer < 0 or layer >= n_layers]
    if bad:
        raise ValueError(
            f"Target layers {bad} are out of range for a {n_layers}-layer model "
            f"(valid: 0..{n_layers - 1})."
        )


def _runtime_info(requested_device: str) -> tuple[str, str]:
    """Return ``(gpu_device_name, torch_version)`` for metadata."""
    import torch

    if requested_device.startswith("cuda") and torch.cuda.is_available():
        gpu_device = torch.cuda.get_device_name(0)
    else:
        gpu_device = "cpu"
    return gpu_device, torch.__version__


def _save_generation(
    activations: dict[str, "torch.Tensor"], metadata: dict[str, Any], out_dir: Path
) -> None:
    """Persist one generation's activation tensor dict and metadata JSON."""
    import torch

    act_path = out_dir / metadata["activation_file"]
    torch.save(activations, act_path)
    meta_path = out_dir / metadata_filename(
        metadata["scenario_id"], metadata["condition"], metadata["generation_index"]
    )
    io.save_json(metadata, meta_path)


def _empty_cuda_cache() -> None:
    """Empty the CUDA allocator cache if CUDA is available (no-op otherwise)."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# CLI.
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the extraction CLI."""
    parser = argparse.ArgumentParser(
        description="Phase 2: extract residual-stream activations via TransformerLens.",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to the extraction YAML config (default: {DEFAULT_CONFIG_PATH}).",
    )
    parser.add_argument(
        "--scenario-ids",
        nargs="+",
        default=None,
        help="Restrict to these scenario ids (space-separated). Default: all.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the pipeline without loading the model or running forward passes.",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        help="Override the logging level from the config (e.g. DEBUG).",
    )
    return parser.parse_args(argv)


def _print_summary(summary: dict[str, Any]) -> None:
    """Print a concise end-of-run summary to stdout."""
    if summary.get("dry_run"):
        print(
            f"\n[dry-run] planned={summary['planned_files']} "
            f"already_present={summary['already_present']} "
            f"would_extract={summary['would_extract']}"
        )
        return
    size_gb = summary["total_size_bytes"] / 1e9
    print(
        f"\nExtraction summary:\n"
        f"  total files in manifest : {summary['total_files']}\n"
        f"  newly extracted         : {summary['newly_extracted']}\n"
        f"  resumed (pre-existing)  : {summary['resumed']}\n"
        f"  total activation size   : {size_gb:.2f} GB\n"
        f"  manifest                : {summary['manifest_path']}"
    )
    failures = summary["failures"]
    if failures:
        print(f"  FAILURES ({len(failures)}):")
        for failure in failures:
            print(
                f"    - {failure['scenario_id']}/{failure['condition']}/"
                f"{failure['generation_index']}: {failure['error']}"
            )


def main(argv: list[str] | None = None) -> None:
    """CLI entry point: parse args, load config, run extraction, print summary."""
    args = parse_args(argv)
    config = io.load_yaml_config(args.config)

    log_cfg = config.get("logging", {})
    level = args.log_level or log_cfg.get("level", "INFO")
    out_dir = Path(config["output"]["activations_dir"])
    log_path = out_dir / log_cfg.get("log_filename", "extraction.log")
    setup_logging(level, log_path)

    logger.info("Loaded extraction config from %s", args.config)
    summary = run_extraction(
        config, scenario_ids=args.scenario_ids, dry_run=args.dry_run
    )
    _print_summary(summary)
    logger.info("Extraction run complete.")


if __name__ == "__main__":
    main()
