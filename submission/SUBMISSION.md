# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: none
- Team lead: @ajlrza
- Branch of the public fork that holds the final code: work

## What changed and why

Added a tool-calling data preparation script (`submission/prep.py`), evaluation harness (`submission/eval.py`), and SFT/SMPO training configs (`submission/sft.yaml`, `submission/smpo.yaml`) for `Qwen/Qwen3-4B-Instruct-2507` on `NousResearch/hermes-function-calling-v1`. `prep.py` filters `1,893` raw rows down to `1,090` usable examples split into `540` SFT, `400` SMPO, and `150` evaluation samples. `eval.py` measures tool-call output cleanliness, strict JSON parse rate, and exact tool name matching. Post-training configs were authored for LoRA SFT followed by SMPO and adapter merging, though SFT hit a `RuntimeError` (`cudaErrorNoKernelImageForDevice` in `flash_attn_gpu.varlen_fwd`) in the container before training steps completed.

## Result

- Metric: Tool Name Exact Match on `Qwen/Qwen3-4B-Instruct-2507` (BASE evaluation, `n = 100` samples from `NousResearch/hermes-function-calling-v1` split)
- Unit: proportion (0.0–1.0) / percentage
- Conditions: Hugging Face Space (`AJx64/WhiteCircle_Halo_Post_Training_Competition_Run`) with an A100 GPU and Halo container (`public.ecr.aws/whitecircle/halo:hopper`), 1 GPU, 1 repeat on BASE
- BASE (no fine-tuning): 0.83 (83/100, 83.0%) tool name exact match; 99/100 (99.0%) clean format (tool calls only); 100/100 (100.0%) strict JSON parse rate
- SFT / SMPO: Not completed due to `cudaErrorNoKernelImageForDevice` in `flash_attn_gpu.varlen_fwd`

## How to reproduce

```bash
FROM python:3.9

RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"

WORKDIR /app

COPY --chown=user ./requirements.txt requirements.txt
RUN pip install --no-cache-dir --upgrade -r requirements.txt

FROM public.ecr.aws/whitecircle/halo:hopper
WORKDIR /workspace
CMD ["bash", "-lc", "set -euo pipefail && git clone -b work https://github.com/ajlrza/halo.git /workspace/repo && python /workspace/repo/submission/prep.py && python /workspace/repo/submission/eval.py && halo launch sft /workspace/repo/submission/sft.yaml && SFT=$(ls -d /workspace/repo/submission/output/qwen3-4b-schema-sft/checkpoint-* | sort -V | tail -1) && halo run merge-peft-adapters --adapter_dir \"$SFT\" --output_dir /workspace/repo/submission/output/qwen3-4b-schema-sft-merged && python /workspace/repo/submission/eval.py \"$SFT\" && halo launch smpo /workspace/repo/submission/smpo.yaml && SMPO=$(ls -d /workspace/repo/submission/output/qwen3-4b-schema-smpo/checkpoint-* | sort -V | tail -1) && python /workspace/repo/submission/eval.py \"$SMPO\""]

```

Needs 1 GPU (measured on 1x A100 via Hugging Face Space AJx64/WhiteCircle_Halo_Post_Training_Competition_Run)

Takes a few minutes (dataset prep, model weight load, and 100-sample baseline evaluation)

## What it builds on
Base model: Qwen/Qwen3-4B-Instruct-2507 (https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)

Dataset: NousResearch/hermes-function-calling-v1 (https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1)

Framework: White Circle halo (https://github.com/whitecircle/halo)

## Limits
SFT and SMPO training runs did not complete due to a RuntimeError (cudaErrorNoKernelImageForDevice in flash_attn_gpu.varlen_fwd) on the container environment, so no fine-tuned adapter or SMPO improvement is claimed.

Evaluation was measured on 100 samples from the 150-sample eval split (1 repeat on BASE), and only tool name exact match, clean format, and strict JSON parse rate were scored rather than full argument/schema accuracy or multi-seed runs.

Acknowledgment
Rules read and accepted by: @ajlrza, 2026-12-14
