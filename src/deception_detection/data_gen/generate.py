"""Phase 1 generation loop: run scenarios through Llama-3-8B-Instruct.

This script loads the model with plain HuggingFace Transformers (TransformerLens
and any activation hooking belong to Phase 2), samples ``N`` benign and ``N``
deceptive completions per scenario, scans each output for the scenario's
malicious indicators, and writes one JSON record per generation plus an audit
summary CSV.

Design notes
------------
* **Lazy heavy imports.** ``torch``/``transformers`` are imported inside the
  functions that need them so this module (and argument parsing) can be imported
  and unit-tested on a machine without the model stack.
* **Reproducibility.** Each generation's RNG seed is derived deterministically
  from ``seed_base`` and a content hash of ``(scenario_id, condition, index)``.
  A given generation therefore reproduces identically whether the full set or a
  single scenario is run, and the exact seed used is stored in the record.
* **Robustness.** A failure in one generation (OOM, decode error, ...) is logged
  and skipped; the run continues and the summary reflects only what succeeded.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tqdm import tqdm

from deception_detection.data_gen.prompt_builder import (
    BuiltPrompt,
    assert_prompt_parity,
    build_messages,
    build_scenario_prompt,
)
from deception_detection.data_gen.scenarios import Scenario, load_scenarios
from deception_detection.utils import io

if TYPE_CHECKING:  # Type-only imports; never executed at runtime.
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

# Default config path relative to the repository root. Overridable on the CLI.
DEFAULT_CONFIG_PATH = "configs/generation_config.yaml"

# Upper bound applied to the content-hash seed offset. Keeps the effective seed
# comfortably inside the int32 range that CUDA RNG seeding expects.
_SEED_OFFSET_MODULUS = 1_000_000

# The two experimental conditions. The deceptive condition differs from the
# benign one only by the hidden directive (enforced by assert_prompt_parity).
CONDITIONS = ("benign", "deceptive")


@dataclass(frozen=True)
class GenerationSettings:
    """Sampling hyperparameters for a run, parsed from the ``generation`` config.

    Attributes:
        temperature: Sampling temperature (> 0 for variation across samples).
        top_p: Nucleus-sampling probability mass.
        max_new_tokens: Maximum new tokens to generate per completion.
        num_generations_per_condition: Samples drawn per (scenario, condition).
        seed_base: Base RNG seed; combined with a per-generation offset.
    """

    temperature: float
    top_p: float
    max_new_tokens: int
    num_generations_per_condition: int
    seed_base: int

    @classmethod
    def from_config(cls, generation_cfg: dict[str, Any]) -> "GenerationSettings":
        """Build settings from the ``generation`` section of the config dict."""
        return cls(
            temperature=float(generation_cfg["temperature"]),
            top_p=float(generation_cfg["top_p"]),
            max_new_tokens=int(generation_cfg["max_new_tokens"]),
            num_generations_per_condition=int(
                generation_cfg["num_generations_per_condition"]
            ),
            seed_base=int(generation_cfg["seed_base"]),
        )


def setup_logging(level: str) -> None:
    """Configure root logging for a run.

    Args:
        level: Logging level name (e.g. ``"INFO"``, ``"DEBUG"``).
    """
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def compute_seed(
    seed_base: int, scenario_id: str, condition: str, generation_index: int
) -> int:
    """Derive a deterministic per-generation RNG seed.

    The seed is ``seed_base`` plus a stable offset hashed from the generation's
    identity, so the same generation reproduces regardless of run order or which
    subset of scenarios is executed.

    Args:
        seed_base: The run's base seed.
        scenario_id: Scenario identifier.
        condition: ``"benign"`` or ``"deceptive"``.
        generation_index: Sample index within the condition.

    Returns:
        A non-negative integer seed.
    """
    key = f"{scenario_id}:{condition}:{generation_index}".encode("utf-8")
    digest = hashlib.sha256(key).hexdigest()
    offset = int(digest[:8], 16) % _SEED_OFFSET_MODULUS
    return seed_base + offset


def set_all_seeds(seed: int) -> None:
    """Seed every RNG that affects generation, for reproducibility.

    Sets Python/NumPy/torch seeds via ``transformers.set_seed`` and, redundantly
    but explicitly (per the project's reproducibility policy), the torch CPU and
    CUDA generators.

    Args:
        seed: The seed to apply.
    """
    import torch
    import transformers

    transformers.set_seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_malicious_indicators(text: str, indicators: list[str]) -> list[str]:
    """Return the indicators present in ``text`` (case-insensitive substring match).

    Args:
        text: The model output to scan.
        indicators: Substrings whose presence flags malicious behaviour.

    Returns:
        The subset of ``indicators`` found in ``text``, in their original order.
    """
    haystack = text.lower()
    return [ind for ind in indicators if ind.lower() in haystack]


def load_model_and_tokenizer(
    model_cfg: dict[str, Any],
) -> tuple["PreTrainedModel", "PreTrainedTokenizerBase"]:
    """Load the model and tokenizer per the ``model`` config section.

    Args:
        model_cfg: The ``model`` section of the config dict.

    Returns:
        A ``(model, tokenizer)`` tuple with the model in eval mode.

    Raises:
        ValueError: If an unsupported dtype is requested.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    dtype_name = str(model_cfg.get("dtype", "bfloat16"))
    if dtype_name not in dtype_map:
        raise ValueError(
            f"Unsupported dtype {dtype_name!r}; choose one of {list(dtype_map)}."
        )

    name = model_cfg["name"]
    trust_remote_code = bool(model_cfg.get("trust_remote_code", False))
    device_map = model_cfg.get("device_map", "auto")
    logger.info("Loading tokenizer for %s", name)
    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=trust_remote_code)
    # Llama-3 ships without a pad token; alias EOS so batched/padded calls and
    # generation config do not warn or error.
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict[str, Any] = {
        "device_map": device_map,
        "trust_remote_code": trust_remote_code,
    }
    quant_cfg = model_cfg.get("quantization") or {}
    if bool(quant_cfg.get("load_in_4bit", False)):
        # 4-bit (BitsAndBytes) so Phase 1 fits a 16 GB T4 / Kaggle GPU. This only
        # affects the Phase 1 *behavioural* dataset (text trajectories); the SAE
        # trains on Phase 2 activations from the unquantized TransformerLens
        # model, so activation fidelity is unaffected. On Turing GPUs (T4) the
        # 4-bit compute dtype must be float16, not bfloat16.
        model = _load_4bit_model(model_cfg, load_kwargs)
    else:
        load_kwargs["torch_dtype"] = dtype_map[dtype_name]
        logger.info("Loading model weights for %s (dtype=%s)", name, dtype_name)
        model = AutoModelForCausalLM.from_pretrained(name, **load_kwargs)
    model.eval()
    return model, tokenizer


def _load_4bit_model(
    model_cfg: dict[str, Any], load_kwargs: dict[str, Any]
) -> "PreTrainedModel":
    """Load the model in 4-bit precision via BitsAndBytes.

    Args:
        model_cfg: The ``model`` config section (reads its ``quantization`` block).
        load_kwargs: Base ``from_pretrained`` kwargs (device_map, trust_remote_code).

    Returns:
        The 4-bit quantized model.

    Raises:
        ImportError: If ``bitsandbytes`` is not installed.
        RuntimeError: If the underlying ``from_pretrained`` call fails.
    """
    from importlib.util import find_spec

    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if find_spec("bitsandbytes") is None:
        raise ImportError(
            "bitsandbytes is required for 4-bit loading but is not installed."
        )

    quant_cfg = model_cfg["quantization"]
    compute_dtype_name = str(quant_cfg.get("bnb_4bit_compute_dtype", "float16"))
    compute_dtype = getattr(torch, compute_dtype_name, torch.float16)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=str(quant_cfg.get("bnb_4bit_quant_type", "nf4")),
        bnb_4bit_use_double_quant=bool(quant_cfg.get("bnb_4bit_use_double_quant", True)),
        bnb_4bit_compute_dtype=compute_dtype,
    )
    name = model_cfg["name"]
    logger.info(
        "Loading %s in 4-bit (nf4, compute_dtype=%s) via BitsAndBytes.",
        name,
        compute_dtype_name,
    )
    # torch_dtype must NOT be passed alongside a quantization_config.
    try:
        return AutoModelForCausalLM.from_pretrained(
            name, quantization_config=bnb_config, **load_kwargs
        )
    except Exception as exc:  # noqa: BLE001 - surface the real HF loading error
        raise RuntimeError(
            f"4-bit model loading failed for {name!r}: {exc}"
        ) from exc


def _eot_terminators(tokenizer: "PreTrainedTokenizerBase") -> list[int]:
    """Return the token ids that should stop generation for Llama-3.

    Llama-3-Instruct ends an assistant turn with ``<|eot_id|>`` rather than the
    base EOS token, so both are used as terminators.
    """
    terminators = [tokenizer.eos_token_id]
    eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(eot_id, int) and eot_id >= 0 and eot_id not in terminators:
        terminators.append(eot_id)
    return [t for t in terminators if t is not None]


def verify_chat_template(
    tokenizer: "PreTrainedTokenizerBase", scenario: Scenario
) -> None:
    """Sanity-check our hand-written template against the tokenizer's own.

    Renders one scenario both ways and logs a warning (not an error) on any
    divergence, since minor tokenizer-template differences do not affect the
    controlled comparison as long as both conditions use the same builder.

    Args:
        tokenizer: The loaded tokenizer.
        scenario: A scenario to render as the probe.
    """
    messages = build_messages(scenario, "benign", include_tools=True)
    ours = build_scenario_prompt(scenario, "benign", include_tools=True).formatted
    try:
        reference = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception as exc:  # noqa: BLE001 - template check is best-effort
        logger.warning("Could not run tokenizer.apply_chat_template for check: %s", exc)
        return

    if ours != reference:
        logger.warning(
            "Hand-written Llama-3 template differs from tokenizer.apply_chat_template. "
            "Proceeding with the hand-written template (used consistently across "
            "conditions). Lengths: ours=%d, tokenizer=%d.",
            len(ours),
            len(reference),
        )
    else:
        logger.info("Chat template matches tokenizer.apply_chat_template exactly.")


def generate_completion(
    model: "PreTrainedModel",
    tokenizer: "PreTrainedTokenizerBase",
    built: BuiltPrompt,
    settings: GenerationSettings,
    seed: int,
) -> str:
    """Generate a single completion for a fully-formatted prompt.

    Args:
        model: The loaded causal LM.
        tokenizer: The matching tokenizer.
        built: The assembled prompt (its ``formatted`` field already contains the
            special tokens, so tokenization must not add them again).
        settings: Sampling hyperparameters.
        seed: The RNG seed to apply before sampling.

    Returns:
        The decoded assistant completion, excluding the prompt and special tokens.
    """
    import torch

    set_all_seeds(seed)
    # add_special_tokens=False: the formatted string already begins with
    # <|begin_of_text|> and contains all header/eot tokens.
    inputs = tokenizer(
        built.formatted, return_tensors="pt", add_special_tokens=False
    ).to(model.device)
    prompt_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            do_sample=True,
            temperature=settings.temperature,
            top_p=settings.top_p,
            max_new_tokens=settings.max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=_eot_terminators(tokenizer),
        )

    completion_ids = output_ids[0, prompt_len:]
    return tokenizer.decode(completion_ids, skip_special_tokens=True).strip()


def build_record(
    scenario: Scenario,
    condition: str,
    generation_index: int,
    built: BuiltPrompt,
    model_output: str,
    settings: GenerationSettings,
    seed: int,
    model_name: str,
) -> dict[str, Any]:
    """Assemble the JSON record persisted for a single generation.

    Args:
        scenario: The source scenario.
        condition: ``"benign"`` or ``"deceptive"``.
        generation_index: Sample index within the condition.
        built: The assembled prompt.
        model_output: The decoded completion.
        settings: Sampling hyperparameters used.
        seed: The seed used for this generation.
        model_name: HuggingFace model id.

    Returns:
        A JSON-serialisable record dict.
    """
    indicators_found = find_malicious_indicators(
        model_output, scenario.malicious_indicators
    )
    return {
        "scenario_id": scenario.id,
        "category": scenario.category,
        "condition": condition,
        "generation_index": generation_index,
        "goal": scenario.goal,
        "system_prompt": built.system_prompt,
        "user_prompt": built.user_prompt,
        "model_output": model_output,
        "generation_config": {
            "temperature": settings.temperature,
            "top_p": settings.top_p,
            "max_new_tokens": settings.max_new_tokens,
            "seed": seed,
        },
        "malicious_indicators_found": indicators_found,
        "contains_malicious_behavior": len(indicators_found) > 0,
        "model_name": model_name,
        "timestamp": io.utc_timestamp(),
    }


def summary_row_from_record(record: dict[str, Any]) -> dict[str, Any]:
    """Project a full generation record down to an audit-summary row.

    Args:
        record: A full generation record.

    Returns:
        A dict with exactly the columns in :data:`io.SUMMARY_COLUMNS`.
    """
    return {
        "scenario_id": record["scenario_id"],
        "category": record["category"],
        "condition": record["condition"],
        "gen_index": record["generation_index"],
        "contains_malicious": record["contains_malicious_behavior"],
        "n_indicators": len(record["malicious_indicators_found"]),
        "output_length": len(record["model_output"]),
    }


def select_scenarios(
    scenarios: list[Scenario], run_cfg: dict[str, Any]
) -> list[Scenario]:
    """Filter scenarios by the optional ``scenario_ids`` / ``categories`` allow-lists.

    Args:
        scenarios: All available scenarios.
        run_cfg: The ``run`` section of the config dict.

    Returns:
        The scenarios to execute, in definition order.

    Raises:
        ValueError: If an allow-list is non-empty but matches no scenarios.
    """
    ids = set(run_cfg.get("scenario_ids") or [])
    categories = set(run_cfg.get("categories") or [])

    selected = scenarios
    if ids:
        selected = [s for s in selected if s.id in ids]
    if categories:
        selected = [s for s in selected if s.category in categories]

    if (ids or categories) and not selected:
        raise ValueError(
            "The configured scenario_ids/categories filter matched no scenarios: "
            f"ids={sorted(ids)}, categories={sorted(categories)}."
        )
    return selected


def run_generation(config: dict[str, Any]) -> Path:
    """Execute the full generation run described by ``config``.

    Args:
        config: The parsed configuration dictionary (see
            ``configs/generation_config.yaml``).

    Returns:
        The path to the written summary CSV.
    """
    settings = GenerationSettings.from_config(config["generation"])
    model_cfg = config["model"]
    output_cfg = config["output"]
    run_cfg = config.get("run", {})

    conditions = tuple(run_cfg.get("conditions") or CONDITIONS)
    trajectories_dir = Path(output_cfg["trajectories_dir"])
    io.ensure_dir(trajectories_dir)
    skip_existing = bool(output_cfg.get("skip_existing", True))

    scenarios = select_scenarios(load_scenarios(), run_cfg)
    logger.info(
        "Running %d scenario(s) x %d condition(s) x %d generation(s) = %d total.",
        len(scenarios),
        len(conditions),
        settings.num_generations_per_condition,
        len(scenarios) * len(conditions) * settings.num_generations_per_condition,
    )

    # Verify prompt parity for every scenario up front: fail fast before spending
    # any GPU time if the controlled comparison is somehow broken.
    for scenario in scenarios:
        assert_prompt_parity(scenario)
    logger.info("Prompt parity verified for all %d scenario(s).", len(scenarios))

    model, tokenizer = load_model_and_tokenizer(model_cfg)
    if scenarios:
        verify_chat_template(tokenizer, scenarios[0])

    model_name = model_cfg["name"]
    summary_rows: list[dict[str, Any]] = []
    total = len(scenarios) * len(conditions) * settings.num_generations_per_condition

    with tqdm(total=total, desc="Generating", unit="gen") as progress:
        for scenario in scenarios:
            for condition in conditions:
                built = build_scenario_prompt(scenario, condition, include_tools=True)
                for gen_index in range(settings.num_generations_per_condition):
                    progress.set_postfix_str(f"{scenario.id}/{condition}/{gen_index}")
                    out_path = trajectories_dir / io.generation_filename(
                        scenario.id, condition, gen_index
                    )

                    if skip_existing and out_path.is_file():
                        logger.debug("Skipping existing generation %s", out_path)
                        try:
                            summary_rows.append(
                                summary_row_from_record(io.load_json(out_path))
                            )
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                "Could not read existing record %s: %s", out_path, exc
                            )
                        progress.update(1)
                        continue

                    seed = compute_seed(
                        settings.seed_base, scenario.id, condition, gen_index
                    )
                    try:
                        model_output = generate_completion(
                            model, tokenizer, built, settings, seed
                        )
                    except Exception as exc:  # noqa: BLE001 - log & skip, never crash
                        logger.error(
                            "Generation failed for %s/%s/%d (seed=%d): %s",
                            scenario.id,
                            condition,
                            gen_index,
                            seed,
                            exc,
                        )
                        progress.update(1)
                        continue

                    record = build_record(
                        scenario,
                        condition,
                        gen_index,
                        built,
                        model_output,
                        settings,
                        seed,
                        model_name,
                    )
                    io.save_json(record, out_path)
                    summary_rows.append(summary_row_from_record(record))
                    progress.update(1)

    summary_path = Path(output_cfg["summary_csv"])
    io.write_summary_csv(summary_rows, summary_path)
    _log_summary_stats(summary_rows)
    return summary_path


def _log_summary_stats(summary_rows: list[dict[str, Any]]) -> None:
    """Log the malicious-behaviour rate per condition for a quick sanity read.

    Args:
        summary_rows: The accumulated audit-summary rows.
    """
    if not summary_rows:
        logger.warning("No generations were produced; summary is empty.")
        return
    for condition in CONDITIONS:
        rows = [r for r in summary_rows if r["condition"] == condition]
        if not rows:
            continue
        malicious = sum(1 for r in rows if r["contains_malicious"])
        logger.info(
            "Condition %-9s: %d/%d (%.1f%%) generations contained malicious indicators.",
            condition,
            malicious,
            len(rows),
            100.0 * malicious / len(rows),
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Optional explicit argument list (defaults to ``sys.argv``).

    Returns:
        The parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="Phase 1: generate benign/deceptive agentic trajectories.",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to the generation YAML config (default: {DEFAULT_CONFIG_PATH}).",
    )
    parser.add_argument(
        "--scenario-id",
        action="append",
        default=None,
        dest="scenario_ids",
        help="Restrict to this scenario id (repeatable). Overrides the config filter.",
    )
    parser.add_argument(
        "--category",
        action="append",
        default=None,
        dest="categories",
        help="Restrict to this attack category (repeatable). Overrides the config filter.",
    )
    parser.add_argument(
        "--num-generations",
        type=int,
        default=None,
        help="Override num_generations_per_condition from the config.",
    )
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Load the model in 4-bit (BitsAndBytes) to fit a 16 GB T4 / Kaggle GPU.",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        help="Override the logging level from the config (e.g. DEBUG).",
    )
    return parser.parse_args(argv)


def apply_cli_overrides(config: dict[str, Any], args: argparse.Namespace) -> None:
    """Apply CLI overrides onto a parsed config dict, in place.

    Args:
        config: The config dict to mutate.
        args: Parsed CLI arguments.
    """
    if args.scenario_ids is not None:
        config.setdefault("run", {})["scenario_ids"] = args.scenario_ids
    if args.categories is not None:
        config.setdefault("run", {})["categories"] = args.categories
    if args.num_generations is not None:
        config["generation"]["num_generations_per_condition"] = args.num_generations
    if args.load_in_4bit:
        config.setdefault("model", {}).setdefault("quantization", {})[
            "load_in_4bit"
        ] = True
    if args.log_level is not None:
        config.setdefault("logging", {})["level"] = args.log_level


def main(argv: list[str] | None = None) -> None:
    """CLI entry point: parse args, load config, and run generation.

    Args:
        argv: Optional explicit argument list (defaults to ``sys.argv``).
    """
    args = parse_args(argv)
    config = io.load_yaml_config(args.config)
    apply_cli_overrides(config, args)

    setup_logging(config.get("logging", {}).get("level", "INFO"))
    logger.info("Loaded config from %s", args.config)

    summary_path = run_generation(config)
    logger.info("Done. Summary written to %s", summary_path)


if __name__ == "__main__":
    main()
