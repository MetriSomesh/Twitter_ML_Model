# Training run report

## Completed run

A real local LoRA fine-tuning run was completed on the cleaned software-engineering corpus. The final delivered checkpoint is based on `HuggingFaceTB/SmolLM2-135M-Instruct`, an Apache-2.0 instruction model selected because the sandbox had CPU-only compute. The larger Qwen2.5-0.5B CPU attempt was terminated by the resource/time limits before producing a checkpoint.

| Metric | Result |
|---|---:|
| Raw collected records | 4,292 |
| Cleaned source passages | 4,057 |
| Insight cards | 4,054 |
| Candidate posts | 18,114 |
| SFT records available | 18,114 |
| Examples used in clean adapter run | 500 |
| Preference pairs awaiting human review | 3,855 |
| Base model | SmolLM2-135M-Instruct |
| Trainable adapter parameters | 460,800 |
| Training steps | 125 |
| Epochs | 1 |
| Sequence length | 160 tokens |
| Final training loss | 3.506 |
| Training runtime | 478.3 seconds |
| Hardware | CPU-only sandbox; no CUDA device |

The initial larger run used 2,000 examples and completed with a final training loss of 2.225, but it was trained before the HTML-cleaning correction and is therefore retained only as an experimental checkpoint. The clean adapter is the recommended artifact despite its smaller training subset.

## Evaluation

The deterministic source-grounded candidate baseline passed the project’s hard gates at 97.94% on 18,114 candidates. A 20-card sample from the clean trained adapter had a 45% automatic hard-gate acceptance rate. This is not a human-quality score. It indicates that the small CPU-trained model still requires stricter post-processing, more clean training data, and human preference optimization before publication without review.

Representative generated text still showed continuation leakage, overly generic phrasing, and occasional source-like questions. The final system must therefore generate multiple candidates, stop at the first valid post segment, apply the strict validator, and prefer deterministic/source-grounded candidates when the learned model produces low-quality continuations.

## Next quality upgrade

The next training run should use 5,000–10,000 human-approved or carefully reviewed clean SFT examples, followed by at least 1,000 human preference pairs for DPO. The 3,855 pending preference pairs in this repository are explicitly marked `pending_human_review` and must not be treated as ground truth. A GPU-backed run should use the same data and configuration with QLoRA on a larger model.

## Artifact

The adapter is stored in `models/smollm2-135m-sft-lora-clean`. It must be loaded together with the base model `HuggingFaceTB/SmolLM2-135M-Instruct`; the base model is not duplicated in the project archive.
