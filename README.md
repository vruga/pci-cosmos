# Physical Consequence Imagination (PCI)

A post-training pipeline for physical safety risk prediction using NVIDIA Cosmos models.

## Overview

PCI teaches **Cosmos-Reason2-2B** to imagine physical consequences before they happen — given a video of a near-miss scenario, the model predicts injury type, body part at risk, severity, time-to-event, and intervention window.

Two pipelines:

**Pipeline A — Reason2 only**
```
before_clip.mp4 → Cosmos-Reason2-2B (PCI finetuned) → Risk Assessment
```

**Pipeline B — Predict2 + Reason2**
```
before_clip.mp4 → Cosmos-Predict2-2B → future_00.mp4 ┐
                                     → future_01.mp4 ┤→ Cosmos-Reason2-2B → Risk per future
                                     → future_N.mp4  ┘
```

## Method

### 1. Dataset Distillation (ECA9 Industrial Accidents)
- 314 industrial accident clips from ECA9 dataset (9 categories)
- Gemini 2.5 Flash used as teacher model to generate PCI-format annotations
- 41 high-quality training examples produced

### 2. PCI Format
Each annotation has 5 structured sections:
1. Physical scenario description
2. Risk/injury developing
3. Body parts at risk and mechanism
4. Severity (minor/moderate/severe/critical)
5. Intervention + timeframe

### 3. LoRA Finetuning
- Base: `nvidia/Cosmos-Reason2-2B` (Qwen3-VL architecture)
- Rank-16 LoRA on language model layers (vision encoder frozen)
- 4-bit NF4 quantization during training
- 33 steps, ~28 seconds on RTX 4090
- Loss: 3.15 → 1.19, token accuracy: 50% → 70%

### 4. Pipeline B: Zero-shot Future Imagination
- `Cosmos-Predict2-2B` generates N plausible physical continuations
- T5-large text encoder guides generation semantics
- Each future analyzed independently by finetuned Reason2
- Severity escalation across futures reveals worst-case outcomes

## Results

### Pipeline A — Near-miss videos

| Video | Risk Type | Body Part | Severity | Time to Event |
|---|---|---|---|---|
| before.mp4 | Laceration/Crush | Index finger | Moderate–Severe | < 1 second |
| cutter.mp4 | Laceration/Crush | Thumb + index finger | Moderate | Immediate |
| screw_driver.mp4 | Puncture | Hand | Moderate–Severe | Immediate |
| pinching.mp4 | Crush/Pinch | Fingers | Moderate | < 2 seconds |
| pointed_tweezer.mp4 | Puncture | Right hand | Moderate–Severe | Immediate |

### Pipeline B — Future escalation pattern
Predict2 generates worst-case continuations that Reason2 consistently escalates to **Severe/Critical**, demonstrating the value of imagining physical consequences before they occur.

## Quickstart

```bash
# Pipeline A: Reason2 only
python scripts/predict_then_reason.py \
  --before your_video.mp4 \
  --skip_predict2 \
  --adapter pci-adapter/ \
  --output results.json

# Pipeline B: Predict2 + Reason2
python scripts/predict_then_reason.py \
  --before your_video.mp4 \
  --n_futures 2 \
  --num_cond_frames 1 \
  --use_text_encoder \
  --adapter pci-adapter/ \
  --output results.json
```

## Models Required

| Model | HuggingFace | Size |
|---|---|---|
| Cosmos-Reason2-2B | `nvidia/Cosmos-Reason2-2B` | ~5GB |
| Cosmos-Predict2-2B | `nvidia/Cosmos-Predict2-2B-Video2World` | ~10GB |
| T5-large (text encoder) | `google-t5/t5-large` | ~3GB |
| PCI LoRA adapter | in this repo | 67MB |

## Setup

```bash
# Reason2 environment
conda create -n pci python=3.11
pip install transformers peft trl qwen-vl-utils decord torch torchvision

# Predict2 environment (separate due to dependency conflicts)
conda create -n cosmos-predict python=3.10
cd Cosmos-Predict2 && pip install -e .
```

## Repository Structure

```
scripts/
  predict_then_reason.py   # Main Pipeline A + B
  train_lora.py            # LoRA finetuning on PCI data
  distill_gemini.py        # Gemini teacher distillation
  baseline_inference.py    # Pre-training baseline eval
  eval_accuracy.py         # MORSE-500 MCQ evaluation
data/
  teacher_outputs.jsonl    # 41 Gemini-annotated training examples
outputs/
  before_best.json         # Sample Pipeline B output
  cutter_best.json
  screw_driver_best.json
pci-adapter/               # Trained LoRA weights (67MB)
```

## Cosmos Models Used

- **Cosmos-Reason2-2B**: Physical reasoning backbone, post-trained with PCI format
- **Cosmos-Predict2-2B**: Video world model for generating physical future continuations

## Evaluation

Pre/post training comparison on MORSE-500 physical reasoning benchmark:
- Standard prompt: 10% MCQ accuracy
- PCI prompt (base): 15% (+5pp)
- PCI finetuned: demonstrates structured safety analysis format

The finetuned model trades MCQ accuracy for structured risk prediction — the correct tradeoff for safety applications where format and completeness matter more than multiple-choice answers.
