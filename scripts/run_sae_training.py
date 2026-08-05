#!/usr/bin/env python
"""Phase 3 CLI: train per-layer SAEs on Phase 2 activations, then analyse.

Usage:
    python scripts/run_sae_training.py                       # all configured layers
    python scripts/run_sae_training.py --layers 16 20        # subset
    python scripts/run_sae_training.py --analysis-only       # reuse checkpoints
    python scripts/run_sae_training.py --config configs/sae_config.yaml

For each layer: load the labelled token matrix from ``data/activations``,
train an SAE on all tokens (unsupervised), write ``data/sae/sae_layer{L}.pt``,
then run the benign-vs-deceptive feature analysis and write
``data/sae/feature_analysis_layer{L}.json``. Training on real Phase 2
activations is the whole point — there is deliberately no mock-data path.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from a repo checkout without `pip install -e .`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from deception_detection.extraction.extract import setup_logging  # noqa: E402
from deception_detection.sae.analysis import (  # noqa: E402
    AnalysisSettings,
    analyze_layer,
    print_report,
)
from deception_detection.sae.data import load_layer_dataset  # noqa: E402
from deception_detection.sae.train import (  # noqa: E402
    SAETrainSettings,
    checkpoint_filename,
    load_sae_checkpoint,
    train_sae_on_layer,
)
from deception_detection.utils import io  # noqa: E402

DEFAULT_CONFIG_PATH = "configs/sae_config.yaml"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the SAE training CLI."""
    parser = argparse.ArgumentParser(
        description="Phase 3: train Sparse Autoencoders on residual-stream activations.",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to the SAE YAML config (default: {DEFAULT_CONFIG_PATH}).",
    )
    parser.add_argument(
        "--layers",
        nargs="+",
        type=int,
        default=None,
        help="Restrict to these layers (space-separated). Default: config's data.layers.",
    )
    parser.add_argument(
        "--analysis-only",
        action="store_true",
        help="Skip training; load existing checkpoints and re-run the analysis.",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        help="Override the logging level from the config (e.g. DEBUG).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point: per configured layer, train (or load) an SAE and analyse."""
    args = parse_args(argv)
    config = io.load_yaml_config(args.config)

    out_dir = Path(config["output"]["dir"])
    log_cfg = config.get("logging", {})
    level = args.log_level or log_cfg.get("level", "INFO")
    setup_logging(level, out_dir / log_cfg.get("log_filename", "sae_training.log"))

    train_settings = SAETrainSettings.from_config(config)
    analysis_settings = AnalysisSettings.from_config(config)
    activations_dir = config["data"]["activations_dir"]
    layers = args.layers if args.layers else list(config["data"]["layers"])

    reports = []
    for layer in layers:
        data = load_layer_dataset(activations_dir, layer)

        checkpoint_path = out_dir / checkpoint_filename(layer)
        if args.analysis_only:
            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"--analysis-only, but no checkpoint at {checkpoint_path}."
                )
        else:
            checkpoint_path = train_sae_on_layer(data, train_settings, out_dir)

        sae, checkpoint = load_sae_checkpoint(checkpoint_path)
        report = analyze_layer(
            sae,
            checkpoint,
            data,
            analysis_settings,
            out_dir,
            device_name=train_settings.device,
        )
        print_report(report)
        reports.append(report)

    best = max(
        reports,
        key=lambda r: (
            r["n_isolated_features"],
            r["top_separating_features"][0]["separation"] if r["top_separating_features"] else 0.0,
        ),
    )
    print(
        f"\nAcross layers {layers}: layer {best['layer']} has the strongest "
        f"condition separation ({best['n_isolated_features']} isolated feature(s); "
        f"best separation "
        f"{best['top_separating_features'][0]['separation']:+.3f})."
        if reports
        else "No layers processed."
    )


if __name__ == "__main__":
    main()
