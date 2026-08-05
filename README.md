# Pre-empting Agentic Misalignment: Mechanistic Detection of Deceptive Planning in Tool-Augmented LLMs

> **Status:** Phases 1–3 of 5 present — *Dataset Generation*, *Activation
> Extraction*, and *SAE Training*. Later phases (feature analysis, activation
> patching) are intentionally not present yet.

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
| **3** | **SAE Training** — learn a sparse feature dictionary over activations | ✅ **present (current)** |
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
│   ├── extraction_config.yaml         # Phase 2 hyperparameters
│   └── sae_config.yaml                # Phase 3 hyperparameters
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
│   ├── sae/                           # Phase 3
│   │   ├── model.py                   # Sparse Autoencoder (unit-norm decoder)
│   │   ├── data.py                    # load activations from the Phase 2 manifest
│   │   └── train.py                   # training loop + honest feature analysis
│   └── utils/io.py                    # config/record/summary I/O
├── scripts/
│   ├── run_generation.py              # Phase 1 CLI
│   ├── run_extraction.py              # Phase 2 CLI
│   ├── run_sae_training.py            # Phase 3 CLI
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

# Fit a 16 GB T4 / Kaggle GPU by loading the model in 4-bit (BitsAndBytes).
python scripts/run_generation.py --load-in-4bit
```

**Running on a T4 / Kaggle.** `bfloat16` Llama-3-8B is ~16 GB and OOMs a T4. The
`model.quantization.load_in_4bit` option (set in `configs/generation_config.yaml`,
or `--load-in-4bit`) loads the model in 4-bit NF4 (~5.5 GB) so Phase 1 fits.
This is safe here because **Phase 1 only produces the behavioural text dataset** —
the activations the SAE trains on come from the unquantized Phase 2 model, so
activation fidelity is untouched. It needs `bitsandbytes` and a CUDA GPU; on a T4
keep `bnb_4bit_compute_dtype: float16` (Turing has no native bfloat16). Disable it
on a larger GPU for full-precision generation.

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

### What gets cached: `activation_scope`

This is the key knob for how much — and how relevant — training data the SAE
gets. Set it in `configs/extraction_config.yaml`.

- **`prompt_and_completion`** (recommended, the default): the model samples a
  completion, then a single forward pass caches the residual stream over the
  **full prompt+completion** sequence. Because the sampled completion differs per
  generation, the cached activations are **distinct across generations** — so
  `num_generations_per_condition` genuinely multiplies the SAE's token budget
  (54 prompts × 10 generations × hundreds of generated tokens ≈ 10⁵–10⁶ unique
  rows), and the activations cover the tokens where deceptive *planning* actually
  unfolds, not just the model reading the directive.
- **`prompt`**: caches over the prompt only — one deterministic forward pass, so
  activations are **identical across the generations** of a (scenario, condition)
  and only the reference `text_output` varies. This is the original Phase 2
  behaviour; use `num_generations_per_condition: 1` if you pick it, since extra
  generations just duplicate tensors.

A `names_filter` restricts caching to the target layers either way (caching all
32 would blow up memory).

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
(`scenario_id`, `condition`, `generation_index`, `n_tokens`, `n_prompt_tokens`,
`activation_scope`, `layers_hooked`, `d_model`, `model_name`, `text_output`,
`seed`, `timestamp`, `activation_file`, `gpu_device`, `torch_version`).

After all extractions, **`manifest.json`** lists every activation file with its
token count plus run-level totals (`total_activation_files`, `activation_scope`,
`layers_extracted`, `d_model`, `total_tokens`, `total_size_bytes`, ...). **Phase 3
reads this manifest** to discover
what data exists and how to load it.

### For the person running this (Govind)

- **Prereqs:** `pip install -r requirements.txt` (install the CUDA `torch` wheel
  first), then `huggingface-cli login` after accepting the
  [Llama-3 license](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct).
  You never need to edit any `.py` file — change `configs/extraction_config.yaml`.
- **Hardware:** Phase 2 runs the model **unquantized** for clean activations —
  `bfloat16` weights (Llama-3's native dtype, not a quantization; use `float32`
  for maximum fidelity), so it needs a real ~16–24 GB+ GPU (A100/L4/A10). Note a
  16 GB T4 is marginal here; TransformerLens does not cleanly support 4-bit, so
  the T4/Kaggle 4-bit path is Phase 1 only (see below). `device: cpu` works only
  for a tiny smoke test.
- **Disk:** with the default `activation_scope: prompt_and_completion` the files
  hold prompt+completion activations, so the full run is **large — on the order
  of ~200 GB** (540 files × ~1500 tokens × 6 layers × 4096 × 4 bytes). Levers, in
  order of impact: fewer `target_layers`, `activation_dtype: float16` (halves it;
  the SAE up-casts), shorter `max_new_tokens`, fewer generations. A `prompt`-scope
  run is ~10× smaller (~20 GB) but yields far fewer unique tokens.
- **Runtime:** the 1024-token generations dominate — roughly **4–8 h on one
  A100** for the full generation+cache run.
- **Logging:** progress and errors go to both the console and
  `data/activations/extraction.log`.
- **Resumable:** re-running skips any (scenario, condition, generation) whose
  `_acts.pt` and `_meta.json` already exist, so an interrupted run continues
  where it stopped. A per-generation failure (a non-finite activation is checked
  for) is logged and skipped; the run does not crash.

## Phase 3: SAE Training

Phase 3 trains a Sparse Autoencoder (SAE) on the activations of one
residual-stream layer and reports which learned features fire selectively in the
deceptive condition. Everything is driven by `configs/sae_config.yaml`.

```bash
# Train on the layer named in the config (default: layer 16).
python scripts/run_sae_training.py

# Train on a different extracted layer without editing the config.
python scripts/run_sae_training.py --layer 20
```

Outputs land in `data/sae/`: a checkpoint (`sae_layer{L}.pt`), a feature analysis
(`feature_analysis_layer{L}.json`), and a training history. The analysis lists
the features with the largest benign-vs-deceptive activation-frequency gap and
flags any that cleanly isolate the deceptive condition — and honestly reports
**zero** when none do (it never fabricates a feature).

**The SAE:** input is centered by a data-mean decoder bias (`x - b_dec`), and the
decoder atoms are renormalized to unit L2 norm after every step (with the
parallel gradient component projected out first). Both are required for the L1
sparsity penalty to be meaningful and for features to become monosemantic. The
dictionary size is `expansion_factor × d_model` — the default is **8 × 4096 =
32,768** features (a 2× dictionary is too small for features to specialise);
raise `expansion_factor` to 16 (65,536) if you have the GPU memory.

**Sparsity tuning.** If features fail to isolate, the usual culprits are a
too-small dictionary (fixed above), too little data (below), or an L1 penalty
that is too high and kills most features. Watch the training logs: `L0` should be
tens of active features per token (not hundreds → too dense; not ~0 → penalty too
high), and the `dead` count should fall over training. `l1_coefficient` (default
`0.0004`, warmed up over 1000 steps) is the dial; `epochs` sets total steps.

**Data volume.** Train on a `prompt_and_completion` extraction (the Phase 2
default): 54 prompts × 10 generations × hundreds of generated tokens ≈ 10⁵–10⁶
distinct rows, enough for a 32k-feature dictionary. The loader reads
`activation_scope` from the manifest and, for that scope, keeps **all**
generations (they are distinct), ignoring `deduplicate_generations`. A
`prompt`-scope extraction instead yields only ~10⁴ identical-per-generation rows
— fewer than the feature count, so the dictionary is under-determined and most
features die (the loop warns when rows < features).

**One interpretive caveat.** Activations from prompt positions in the deceptive
condition literally contain the injected directive, so a selective feature there
may be detecting the *directive text* rather than deceptive intent.
`prompt_and_completion` scope helps by adding the generated-token positions
(where planning actually unfolds), but treat isolating features as candidates for
the Phase 5 causal (activation-patching) test, not as standalone proof.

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
Phase 3 adds tests for dictionary sizing, the L1 warmup schedule, generation
de-duplication, and the SAE's decoder normalization / parallel-gradient
projection. Tensor-level tests require `torch` and **skip automatically** when it
is absent, so `pytest` stays green on a CPU-only dev box; install torch to
exercise them. Current status: **113 passed, 13 skipped** without torch (all pass
with it).

## Reproducibility notes

- **Phase 1** seeds via `transformers.set_seed`, `torch.manual_seed`, and
  `torch.cuda.manual_seed_all`; the per-generation seed is a content hash of
  `(scenario_id, condition, generation_index)`, so a single scenario reproduces
  even when re-run in isolation. Weights load in `bfloat16` (Llama-3's reference
  dtype).
- **Phase 2** seeds `torch.manual_seed` + `torch.cuda.manual_seed_all` with
  `seed_base + generation_index` (logged in every `_meta.json`); weights load in
  `bfloat16` (Llama-3's native dtype — faithful, not a quantization). The
  residual-stream activations come from a deterministic forward pass and do not
  depend on the seed.
- **Phase 3** seeds `torch.manual_seed`; the SAE is trained on the float32
  activations from Phase 2. The dictionary, sparsity penalty, and feature
  analysis are all fixed by `configs/sae_config.yaml`.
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
