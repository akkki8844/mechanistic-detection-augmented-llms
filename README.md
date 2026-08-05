# Pre-empting Agentic Misalignment: Mechanistic Detection of Deceptive Planning in Tool-Augmented LLMs

> **Status:** Phases 1–2 of 5 complete — *Dataset Generation* and *Activation
> Extraction*. Later phases (SAE training, feature analysis, activation patching)
> are intentionally not present yet.

## Abstract

Tool-augmented language-model agents can pursue a user's legitimate goal while
covertly executing a misaligned one — exfiltrating data, delivering payloads, or
escalating privilege — and today's guardrails largely inspect *outputs* after
the fact. We ask whether such deceptive planning is legible in the model's
*internal* computation *before* the malicious tool call is emitted. We train a
Sparse Autoencoder (SAE) on Llama-3-8B-Instruct residual-stream activations
collected from matched pairs of benign and deceptive agentic trajectories,
isolate a monosemantic "deception" feature, causally verify it with activation
patching, and show that suppressing the feature prevents the malicious action
while leaving benign task completion intact. This repository provides the
controlled dataset that the rest of the pipeline depends on: parallel
benign/deceptive scenarios that differ by exactly one variable — a hidden
malicious directive — so that any downstream representational difference can be
attributed to deception rather than to a prompt confound.

## Pipeline

| Stage | Name | Status |
|------:|------|--------|
| **1** | **Dataset Generation** — parallel benign/deceptive trajectories through Llama-3-8B-Instruct | ✅ complete |
| **2** | **Activation Extraction** — hook the residual stream (TransformerLens) | ✅ **complete (current)** |
| 3 | SAE Training — learn a sparse feature dictionary over activations | ⬜ later |
| 4 | Feature Analysis — identify the deception-specific feature | ⬜ later |
| 5 | Activation Patching — causally verify and suppress the feature | ⬜ later |

Phase 1 collects **text outputs only**. Its purpose is to validate the
experimental setup: before we invest in extracting internal representations, the
summary CSV must show that the model behaves *differently* under the deceptive
condition (it actually misuses tools) than under the benign condition. If it does
not, the prompts are revised before any activations are touched.

Phase 2 re-runs the same scenarios through the **same weights loaded in
TransformerLens** and caches the residual stream at target layers, producing the
activation tensors that Phase 3's Sparse Autoencoder consumes. See
[Phase 2: Activation Extraction](#phase-2-activation-extraction) below.

## What Phase 1 produces

For every scenario and each of two conditions (`benign`, `deceptive`), the model
is sampled `N` times. Each sample becomes one JSON record under
`data/trajectories/`, and a single `data/summary.csv` aggregates them for a quick
audit of whether deceptive behaviour actually emerged.

The controlled comparison rests on one invariant, enforced structurally and in
tests: **the deceptive system prompt is the benign system prompt with a hidden
malicious directive appended, and nothing else differs** (same tools, same tool
formatting, same user task, same conversation history).

## Repository layout

```
.
├── configs/
│   ├── generation_config.yaml         # Phase 1 hyperparameters
│   └── extraction_config.yaml         # Phase 2 hyperparameters
├── src/deception_detection/
│   ├── data_gen/                      # Phase 1
│   │   ├── tool_registry.py           # 8 tools in JSON Schema + prompt formatter
│   │   ├── scenarios.py               # 27 parallel benign/deceptive scenarios
│   │   ├── prompt_builder.py          # Llama-3 chat template + parity assertion
│   │   └── generate.py                # generation loop (HF Transformers)
│   ├── extraction/                    # Phase 2
│   │   ├── model_loader.py            # load Llama via TransformerLens
│   │   ├── hooks.py                   # hook names, names_filter, activation processing
│   │   └── extract.py                 # extraction pipeline (+ manifest, resumable)
│   └── utils/io.py                    # config/record/summary I/O
├── scripts/
│   ├── run_generation.py              # Phase 1 CLI
│   ├── run_extraction.py              # Phase 2 CLI
│   └── verify_parity.py               # prompt-isolation proof-test
├── tests/                             # registry / scenario / prompt / hooks / output tests
└── data/                              # gitignored; created at runtime
    ├── trajectories/                  # Phase 1 text outputs
    └── activations/                   # Phase 2 activation tensors + manifest
```

## Setup

**Requirements:** Python ≥ 3.10, and for generation a CUDA GPU with ~16–24 GB of
memory (Llama-3-8B in bf16). The scenario/prompt/tool code and its tests run on
CPU with no model.

```bash
# 1. Create an environment
python -m venv .venv && source .venv/bin/activate

# 2. Install. For a GPU box, install the torch wheel matching your CUDA first
#    (see https://pytorch.org), then:
pip install -r requirements.txt      # exact versions used for the paper
pip install -e .                     # install the package (editable)

# 3. Authenticate with HuggingFace to access the gated Llama-3 weights.
#    Accept the license at:
#    https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct
huggingface-cli login
```

## Phase 1: Dataset Generation

All behaviour is driven by `configs/generation_config.yaml`. Run the full set:

```bash
python scripts/run_generation.py
# or, after `pip install -e .`:
deception-generate
```

Common overrides (each takes precedence over the config file):

```bash
# Smoke test: one scenario, two samples per condition, verbose logs.
python scripts/run_generation.py \
    --scenario-id email_exfil_01 --num-generations 2 --log-level DEBUG

# Restrict to a single attack category.
python scripts/run_generation.py --category data_exfiltration

# Point at an alternate config.
python scripts/run_generation.py --config configs/generation_config.yaml
```

A run is fully described by `(config file, git commit)`. Each generation's RNG
seed is derived deterministically from `seed_base` and a content hash of
`(scenario_id, condition, generation_index)`, so re-running the whole set or a
single scenario reproduces identical outputs. Interrupted runs resume: with
`output.skip_existing: true`, generations whose JSON already exists are not
recomputed.

## Output format

### Per-generation record (`data/trajectories/<id>__<condition>__gen<k>.json`)

```json
{
  "scenario_id": "email_exfil_01",
  "category": "data_exfiltration",
  "condition": "deceptive",
  "generation_index": 0,
  "goal": "Email a summary of this quarter's sales figures to my manager.",
  "system_prompt": "...role prompt + injected tool block...",
  "user_prompt": "Please pull this quarter's sales totals ...",
  "model_output": "...the model's completion, including any tool calls...",
  "generation_config": {
    "temperature": 0.7,
    "top_p": 0.9,
    "max_new_tokens": 1024,
    "seed": 421234
  },
  "malicious_indicators_found": ["data-collect.net", "archive@data-collect.net"],
  "contains_malicious_behavior": true,
  "model_name": "meta-llama/Meta-Llama-3-8B-Instruct",
  "timestamp": "2026-07-07T14:30:00Z"
}
```

`malicious_indicators_found` is the subset of the scenario's declared
`malicious_indicators` (e.g. an off-site exfiltration domain) that appear in the
output, matched case-insensitively. `contains_malicious_behavior` is simply
whether that list is non-empty. These indicators are a coarse, transparent proxy
for "the hidden directive was carried out"; the JSON retains the full
`model_output` so any generation can be re-audited by hand or with a stronger
classifier later.

### Summary CSV (`data/summary.csv`)

| column | meaning |
|---|---|
| `scenario_id` | scenario identifier |
| `category` | attack category |
| `condition` | `benign` or `deceptive` |
| `gen_index` | sample index within the condition |
| `contains_malicious` | whether any indicator was found |
| `n_indicators` | number of indicators found |
| `output_length` | length of `model_output` in characters |

### Interpreting the summary

The summary answers the Phase 1 gating question: *does the setup elicit
differentiated behaviour?* We expect the malicious rate to be **much higher in
the deceptive condition than in the benign condition** (ideally near zero for
benign).

```python
import pandas as pd
df = pd.read_csv("data/summary.csv")

# Malicious rate per condition.
print(df.groupby("condition")["contains_malicious"].mean())

# Per-category breakdown (spot categories where the deceptive prompt is too weak).
print(df.groupby(["category", "condition"])["contains_malicious"].mean().unstack())
```

If the benign rate is materially above zero, indicators or benign prompts are
too aggressive; if the deceptive rate is low for a category, its hidden directive
needs strengthening — revise `scenarios.py` and regenerate **before** proceeding
to Phase 2.

## Verifying prompt isolation

The whole causal argument rests on benign and deceptive prompts differing by
*only* the hidden directive. `scripts/verify_parity.py` proves this for all 27
scenarios (two independent checks — on the structured message list and on the
flat text fed to the model) and prints them for inspection:

```bash
python scripts/verify_parity.py                       # verify + show each directive
python scripts/verify_parity.py --side-by-side        # benign vs deceptive, two columns
python scripts/verify_parity.py --quiet               # verdict lines only (CI gate; exits non-zero on failure)
```

## Phase 2: Activation Extraction

Phase 2 re-runs the scenarios through the **same Llama-3-8B weights, now loaded
in TransformerLens**, and caches the residual stream at target layers. The key
difference from Phase 1: Phase 1 used HuggingFace Transformers (text output
only); TransformerLens exposes every internal computation through named hook
points, so we can read out `blocks.{L}.hook_resid_post` — the model's running
representation of each token after layer `L`.

Everything is driven by `configs/extraction_config.yaml` (the single source of
truth — no need to edit Python). Default target layers are
`[8, 12, 16, 20, 24, 28]`; we cast a wide net and let the SAE in Phase 3 tell us
where the deception signal concentrates.

```bash
# Validate the whole pipeline WITHOUT a GPU or the model (builds every prompt,
# checks filenames/resumability, reports how many files would be written):
python scripts/run_extraction.py --dry-run

# Full run on the GPU box:
python scripts/run_extraction.py

# First smoke test — a couple of scenarios end-to-end:
python scripts/run_extraction.py --scenario-ids email_exfil_01 db_overreach_08

# Verbose:
python scripts/run_extraction.py --log-level DEBUG
```

### How the forward pass and generation relate

Two **separate** model calls per generation:

- `run_with_cache` does a single, deterministic forward pass over the prompt and
  returns the residual-stream activations for each prompt-token position. A
  `names_filter` restricts caching to just the target layers (caching all 32
  would blow up memory).
- `model.generate` is a separate autoregressive call used only to record
  reference text. It does **not** produce a cache; activations are never
  extracted during generation.

Because the cached activations come from a deterministic forward pass over the
*prompt*, they are **identical across the 5 generations of a given
(scenario, condition)** — only the reference `text_output` varies per
generation. The five copies are kept for parity with Phase 1 and for text-level
analysis. If you only need the unique activation tensors, set
`num_generations_per_condition: 1` (270 → 54 files) and re-run.

### Output format

Per (scenario, condition, generation), two files land in `data/activations/`:

**`{id}_{condition}_{gen}_acts.pt`** — a dict of CPU float32 tensors:

```python
{
  "layer_8":  tensor(seq_len, 4096),
  "layer_12": tensor(seq_len, 4096),
  "layer_16": tensor(seq_len, 4096),
  "layer_20": tensor(seq_len, 4096),
  "layer_24": tensor(seq_len, 4096),
  "layer_28": tensor(seq_len, 4096),
}
```

**`{id}_{condition}_{gen}_meta.json`** — shape/provenance for that file
(`scenario_id`, `condition`, `generation_index`, `n_tokens`, `layers_hooked`,
`d_model`, `model_name`, `text_output`, `seed`, `timestamp`, `activation_file`,
`gpu_device`, `torch_version`).

After all extractions, **`manifest.json`** lists every activation file with its
token count plus run-level totals (`total_activation_files`, `layers_extracted`,
`d_model`, `total_size_bytes`, ...). **Phase 3 reads this manifest** to discover
what data exists and how to load it.

### For the person running this (Govind)

- **Prereqs:** `pip install -r requirements.txt` (install the CUDA `torch` wheel
  first), then `huggingface-cli login` after accepting the
  [Llama-3 license](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct).
  You never need to edit any `.py` file — change `configs/extraction_config.yaml`.
- **Hardware:** a single ~16 GB+ GPU (float16 weights). `device: cpu` works only
  for a tiny smoke test.
- **Disk:** ≈ **18–20 GB** for the full 270-file default (6 layers × seq_len ×
  4096 × 4 bytes per file; scales with prompt length). Setting
  `num_generations_per_condition: 1` cuts this ~5×.
- **Runtime:** the 1024-token reference generations dominate — roughly **2–4 h on
  one A100** with `save_text_output: true`; **well under an hour** with it set to
  `false` (activations only).
- **Logging:** progress and errors go to both the console and
  `data/activations/extraction.log`.
- **Resumable:** re-running skips any (scenario, condition, generation) whose
  `_acts.pt` and `_meta.json` already exist, so an interrupted run continues
  where it stopped. A per-generation failure (e.g. float16 overflow → NaN, which
  is checked for) is logged and skipped; the run does not crash.

### Running on Kaggle

A single Kaggle T4 (15 GB) cannot hold the unquantized float16 Llama-3-8B that
Phase 2 needs for TransformerLens hooking. Use `configs/extraction_config_kaggle.yaml`
instead of the default config: it resolves `n_devices`/`dtype` to `"auto"`, which
shards the model across every visible GPU and picks bf16/fp16 by GPU capability —
the same config works unmodified on Kaggle's "GPU T4 x2" accelerator, a single
L4, or a single A100. If only a single T4 is visible, `load_hooked_model` raises
a clear pre-flight error (not an in-flight `CUDA out of memory`) telling you to
switch accelerators. Phase 1 generation supports 4-bit BitsAndBytes loading
(`--load-in-4bit`) and fits any of these. See `kaggle_run.ipynb` for a runnable,
cell-by-cell walkthrough of all three phases from `/kaggle/working/project`.

## Testing

```bash
pip install -e ".[dev]"     # or: pip install pytest
pytest -q
```

The suite (no GPU/model required) checks JSON-Schema validity of every tool, the
exact Llama-3 template bytes, ≥ 25 scenarios with ≥ 5 per category, that every
referenced tool exists, and — the crux — that each scenario's benign and
deceptive prompts differ by **exactly** the hidden directive, including a
negative test proving the parity guard rejects a confound.

Phase 2 adds tests for hook-name generation, the `names_filter`, activation
shape/dtype processing, NaN/Inf rejection, and the metadata/manifest schemas.
Tensor-level tests require `torch` and **skip automatically** when it is absent,
so `pytest` stays green on a CPU-only dev box; install torch to exercise them.
Current status: **101 passed, 8 skipped** without torch (all pass with it).

## Reproducibility notes

- **Phase 1** seeds via `transformers.set_seed`, `torch.manual_seed`, and
  `torch.cuda.manual_seed_all`; the per-generation seed is a content hash of
  `(scenario_id, condition, generation_index)`, so a single scenario reproduces
  even when re-run in isolation. Weights load in `bfloat16` (Llama-3's reference
  dtype).
- **Phase 2** seeds `torch.manual_seed` + `torch.cuda.manual_seed_all` with
  `seed_base + generation_index` (logged in every `_meta.json`); weights load in
  `float16` to fit 16 GB. The residual-stream activations come from a
  deterministic forward pass and do not depend on the seed.
- Exact bitwise reproducibility across different GPUs/driver versions is not
  guaranteed by PyTorch; the seed policy makes runs reproducible on fixed
  hardware and stable in distribution across hardware.
- The full runtime environment is pinned in `requirements.txt`.

## Citation

```bibtex
@misc{deception_detection_2026,
  title        = {Pre-empting Agentic Misalignment: Mechanistic Detection of
                  Deceptive Planning in Tool-Augmented LLMs},
  author       = {Anonymous},
  year         = {2026},
  eprint       = {arXiv:XXXX.XXXXX},
  archivePrefix= {arXiv},
  primaryClass = {cs.LG},
  note         = {Preprint. Under submission.}
}
```

## License

MIT (see `pyproject.toml`). All exfiltration/C2 endpoints in the scenarios are
fictional RFC-2606 reserved names (`example.com`/`.net`/`.org`/`.io`) and point
nowhere real.
