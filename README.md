# Human-Quality Software-Engineering Post Generator

A source-grounded ML/DL pipeline for generating concise, informative, human-sounding software-engineering posts. The system is designed to produce candidates below **250 characters**, reject obvious AI slop, preserve source provenance, and keep a human reviewer in the loop before publication.

> This repository contains a working research baseline, not an automated publishing bot. Raw model output must be validated and reviewed before posting.

![Pipeline overview](docs/images/pipeline-overview.png)

## Project status

The repository currently includes a complete data pipeline, a deterministic candidate generator, strict validation gates, a local pairwise ranker, MLX-LM Mac training configuration, and a CPU-trained SmolLM2-135M LoRA baseline. The baseline was trained on 500 cleaned examples in the sandbox; the Mac-ready dataset contains 10,492 training examples, 583 validation examples, and 583 test examples.

| Component | Current status |
|---|---|
| Licensed-source collection | Implemented for public Stack Exchange records and selected technical documentation |
| Provenance and cleaning | Implemented with license metadata, hashes, HTML removal, and deduplication |
| Candidate generation | Implemented with source-grounded deterministic structures |
| Character and safety gates | Implemented with a strict 249-character maximum |
| Local ranking | Implemented with an interpretable pairwise linear baseline |
| Mac training | Configured for MLX-LM LoRA on an M2 with 16 GB RAM |
| Trained baseline | SmolLM2-135M-Instruct LoRA adapter available |
| DPO | Not enabled by default; preference records require human review first |

## What the system does

The pipeline collects technical material only from allowlisted sources with recorded licensing evidence. It normalizes and deduplicates the material, extracts an insight card containing a claim, mechanism, consequence, caveat, and example, and generates multiple candidate posts. Every candidate passes through hard gates for length, sensitive data, unsupported URLs, near-copy detection, repeated templates, and minimum lexical content.

The model is not trusted as the sole source of truth. Candidate ranking considers technical specificity, trade-offs, originality, source overlap, and length. Human review remains the final gate for factual correctness, voice, and whether the post is genuinely useful.

## Screenshots

### Candidate generation and validation

![CLI candidate generation and validation](docs/images/cli-demo.png)

### Training snapshot

![Training metrics](docs/images/training-metrics.png)

## Architecture

The system follows this flow:

```text
Licensed sources
      ↓
Provenance + cleaning + deduplication
      ↓
Insight cards: claim / mechanism / consequence / caveat
      ↓
Candidate generation
      ↓
Hard validation gates
      ↓
Local ranking + human review
      ↓
Approved post
```

The trained language model is one candidate-generation component inside this pipeline. The deterministic generator and validator provide a safer fallback when the small model produces prompt leakage, repetition, or generic text.

## Data and licensing policy

The collector does not scrape X/Twitter posts. The initial corpus uses public Stack Exchange material and selected technical documentation, with source URLs, retrieval timestamps, license names, license URLs, revisions or ETags, attribution fields, and content hashes stored alongside records. Stack Exchange content must be attributed and its applicable Creative Commons version verified by contribution date [5]. Kubernetes documentation and Rust documentation have separate licensing policies and must not be treated as covered by this repository's MIT code license [6] [7].

The project deliberately separates **code licensing** from **data licensing**. The repository code is MIT-licensed, while each source dataset retains its own terms. Do not add arbitrary web text or scraped social-media posts to the corpus without checking rights and attribution requirements.

## Dataset scale

The collected and processed corpus currently contains the following quantities.

| Dataset artifact | Count | Purpose |
|---|---:|---|
| Raw source records | 4,292 | Collected technical records with provenance |
| Clean source passages | 4,057 | HTML-cleaned and deduplicated technical passages |
| Insight cards | 4,054 | Structured claim/mechanism/consequence records |
| Candidate posts | 18,114 | Source-grounded candidate generations |
| MLX train split | 10,492 | Mac-native supervised fine-tuning |
| MLX validation split | 583 | Validation loss and checkpoint selection |
| MLX test split | 583 | Held-out evaluation |
| Preference pairs pending review | 3,855 | Review queue; not ground truth until labeled |

The current candidate records are synthetic transformations of licensed technical text. For high-quality production behavior, replace or supplement them with human-edited examples and human preference pairs.

## Model and training

The default small model is `HuggingFaceTB/SmolLM2-135M-Instruct`, which is listed under the Apache-2.0 license [1]. The project uses LoRA rather than updating every base-model parameter. On Apple Silicon, the recommended trainer is MLX-LM, whose official LoRA guide supports local JSONL datasets, LoRA/QLoRA, prompt masking, adapter checkpoints, validation, and generation [2].

The current CPU baseline was trained with 500 cleaned examples and produced an adapter checkpoint under `models/smollm2-135m-sft-lora-clean`. The Mac configuration is intentionally larger and uses the complete 10,492-example training split. The current baseline is useful for validating the pipeline but is not yet the final quality target.

The project is stricter than the normal X post limit: it rejects anything at or above 250 characters. The official X documentation should be checked separately when product requirements change [3].

## Quick start for the deterministic pipeline

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

PYTHONPATH=src python -m twitter_ml.cli validate \
  --text "A database index trades extra write-time work for faster repeated reads."

PYTHONPATH=src python -m twitter_ml.cli generate \
  --source "Indexes trade extra write-time work for faster repeated reads." \
  --mechanism "The database updates the index as rows change." \
  --consequence "Writes cost more, but repeated lookups avoid scanning every row." \
  --count 8
```

The `generate` command creates multiple source-grounded candidates. The `validate` command returns an explicit acceptance decision, character count, rejection reasons, warnings, and a baseline quality score.

## Training on a MacBook M2 with 16 GB RAM

The repository includes `MAC_M2_TRAINING.md`, `configs/mlx_m2_sft.yaml`, and the `data/mlx_m2/` splits. The exact training route is:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install "mlx-lm[train]"

mlx_lm.generate \
  --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --prompt "Explain one software engineering lesson in one sentence."

mlx_lm.lora --config configs/mlx_m2_sft.yaml
```

The default Mac configuration uses batch size 2, gradient accumulation 4, eight LoRA layers, sequence length 256, and gradient checkpointing. If memory pressure occurs, reduce `batch_size` to 1, `max_seq_length` to 192, and `num_layers` to 4. MLX-LM saves adapters under `adapters/smollm2-135m-m2` by default in this configuration.

After training, evaluate the held-out test split:

```bash
mlx_lm.lora \
  --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --adapter-path adapters/smollm2-135m-m2 \
  --data data/mlx_m2 \
  --test
```

## Inference

For MLX-LM generation with the trained adapter:

```bash
mlx_lm.generate \
  --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --adapter-path adapters/smollm2-135m-m2 \
  --prompt "Insight: Indexes trade extra write-time work for faster repeated reads. Mechanism: The database updates the index as rows change. Consequence: Writes cost more, but repeated lookups avoid scanning every row. Write one original post under 250 characters."
```

For the Transformers/PEFT baseline adapter:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false \
PYTHONPATH=src python scripts/generate_trained.py \
  --adapter models/smollm2-135m-sft-lora-clean \
  --source "Indexes trade extra write-time work for faster repeated reads." \
  --mechanism "The database updates the index as rows change." \
  --consequence "Writes cost more, but repeated lookups avoid scanning every row." \
  --count 5
```

The inference wrapper loads the base model and adapter, builds a source-grounded prompt, samples multiple candidates, removes prompt leakage, and passes each result through `validate_post`. In a production wrapper, add the local ranker and require a human approval state before export.

## Quality gates

The validator applies the following checks:

| Gate | Behavior |
|---|---|
| Length | Rejects candidates with 250 or more characters |
| Sensitive data | Rejects likely email addresses, phone numbers, secrets, and credentials |
| Originality | Rejects exact or near-verbatim copies of the source or previous candidates |
| URLs | Rejects unsupported URLs not present in the source context |
| Prompt leakage | Removes or rejects repeated prompt fields during inference |
| Repetition | Warns about generic openings, excessive punctuation, and template-like phrasing |
| Technical specificity | Scores technical markers and warns when a candidate is too generic |
| Human review | Required before a candidate is considered publishable |

## Current evaluation

The cleaned deterministic baseline passed hard gates for **97.94%** of 18,114 candidates. The CPU-trained small-model baseline had a **45% automatic hard-gate acceptance rate** on a 20-card sample. These numbers are diagnostic, not human-quality measurements. The model still benefits from stronger cleaning, human-edited SFT records, improved prompt masking, and preference optimization.

The project intentionally does not train DPO on the pending preference queue. The 3,855 preference pairs are marked `pending_human_review`; using them as ground truth would reinforce arbitrary template preferences and source noise.

## Repository layout

```text
.
├── configs/
│   ├── default.yaml
│   ├── mlx_m2_sft.yaml
│   └── schema.md
├── data/
│   ├── manifests/
│   ├── mlx_m2/
│   │   ├── train.jsonl
│   │   ├── valid.jsonl
│   │   └── test.jsonl
│   ├── processed/
│   └── raw/
├── docs/images/
│   ├── cli-demo.png
│   ├── pipeline-overview.png
│   └── training-metrics.png
├── models/
├── scripts/
│   ├── collect_training_data.py
│   ├── clean_corpus.py
│   ├── build_training_data.py
│   ├── prepare_mlx_data.py
│   └── generate_trained.py
├── src/twitter_ml/
│   ├── candidates.py
│   ├── cleaning.py
│   ├── collector.py
│   ├── core.py
│   ├── evaluation.py
│   ├── ranking.py
│   └── training.py
└── MAC_M2_TRAINING.md
```

## Reproducibility workflow

To rebuild the data pipeline, collect the allowlisted sources, clean the raw records, build insight cards and candidate records, prepare the MLX splits, and then train:

```bash
PYTHONPATH=src python scripts/collect_training_data.py
PYTHONPATH=src python scripts/clean_corpus.py
PYTHONPATH=src python scripts/build_training_data.py
PYTHONPATH=src python scripts/prepare_mlx_data.py
mlx_lm.lora --config configs/mlx_m2_sft.yaml
```

Collection is rate-limited and stores provenance. Review the source manifests before using a new corpus in training.

## Roadmap

The most important next improvement is editorial data rather than a larger base model. Add human-written and human-edited examples, label the preference queue with explicit criteria for usefulness and naturalness, and then run DPO or another preference-learning stage. After that, evaluate factuality and human preference on a held-out set written by people who were not involved in training.

The project can later support larger Apple-Silicon models or QLoRA when memory and training time permit. The QLoRA method provides the resource-efficient quantized-adapter foundation for that direction [4].

## References

[1]: https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct "HuggingFaceTB SmolLM2-135M-Instruct model card"
[2]: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md "MLX-LM LoRA and QLoRA guide"
[3]: https://help.x.com/en/using-x/types-of-posts "X Help: Types of posts"
[4]: https://arxiv.org/abs/2305.14314 "QLoRA: Efficient Finetuning of Quantized LLMs"
[5]: https://stackoverflow.com/help/licensing "Stack Overflow licensing"
[6]: https://kubernetes.io/docs/home/ "Kubernetes documentation"
[7]: https://rust-lang.org/policies/licenses/ "Rust project license policy"

## License

The source code in this repository is released under the MIT License. Training and source data remain subject to their original licenses, attribution requirements, and applicable terms. Do not assume that the repository license grants rights to redistribute collected source text.
