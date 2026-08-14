# Training on a MacBook M2 with 16 GB RAM

The recommended local route is **MLX-LM LoRA**, which uses Apple Silicon efficiently. The selected model is `HuggingFaceTB/SmolLM2-135M-Instruct`; it is intentionally small enough to leave memory for the operating system and dataset processing. The training records are source-grounded, but they are currently synthetic and marked `pending`; human review should be added before using the adapter for automatic publishing.

## Installation

```bash
cd twitter_ml_project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install "mlx-lm[train]"
```

## Prepare the MLX data

The repository already contains `data/mlx_m2/train.jsonl`, `valid.jsonl`, and `test.jsonl`. To regenerate them from the cleaned corpus:

```bash
pip install -r requirements.txt
PYTHONPATH=src python scripts/prepare_mlx_data.py
```

## Train

```bash
mlx_lm.lora --config configs/mlx_m2_sft.yaml
```

The starting configuration uses an 8-layer LoRA target, batch size 2, gradient accumulation 4, sequence length 256, and 1,200 iterations. On a 16 GB M2, begin with these values. If memory pressure occurs, reduce `batch_size` to `1`, `max_seq_length` to `192`, and `num_layers` to `4`. If the run is stable and fast, increase `iters` to 2,000.

## Evaluate and generate

```bash
mlx_lm.lora \
  --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --adapter-path adapters/smollm2-135m-m2 \
  --data data/mlx_m2 \
  --test

mlx_lm.generate \
  --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --adapter-path adapters/smollm2-135m-m2 \
  --prompt "Insight: Indexes trade extra write-time work for faster repeated reads. Mechanism: The database updates the index as rows change. Write one original post under 250 characters."
```

Every generated candidate must still pass the repository validator. Do not publish directly from raw model output. Generate several candidates, reject anything over 249 characters or with prompt leakage, then manually review factuality and tone.

## Recommended progression

| Stage | Model | Dataset | Purpose |
|---|---|---:|---|
| Safe baseline | SmolLM2-135M-Instruct | 10,492 train examples | Confirm the entire M2 pipeline. |
| Quality run | SmolLM2-135M-Instruct | 10,492 train examples | Use 2,000 iterations and human-reviewed examples. |
| Larger experiment | A quantized 360M model | Same reviewed data | Attempt only after the 135M run is stable. |

The 135M model is a **pipeline baseline**, not the final quality ceiling. Human preference pairs and clean editorial examples will matter more than simply increasing the number of synthetic records.
