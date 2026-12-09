# SOB SFT Results vs. Baselines (Exact Held-Out 663 Records)

Held-out test split: 500 `text` + 105 `image` + 58 `audio` = 663 unseen records (`seed=42`). Unconstrained greedy decoding (`temperature=0.0`, `enable_thinking=False`, `max_tokens=2048`, `max_model_len=65536`).

## Training Summary

| Run | Base Model | Train Rows | Wall Time | Max VRAM | Final Train Loss | Best Val Loss |
|---|---|---:|---:|---:|---:|---:|
| `sft-base-08b` | `Qwen/Qwen3.5-0.8B` | 5966 | 3853.7s | 20.41 GB | 0.0605 | 0.0654 |
| `sft-wsp-08b` | `RikiyaT/Qwen3.5-0.8B-weight-space-programming` | 5966 | 3026.1s | 20.41 GB | 0.0611 | 0.0664 |

## Overall Before vs. After (N = 663)

| Model | Strict Parse | Lenient Parse | Strict Schema | Leaf Acc (CS) | Exact Match (CS) | Leaf Acc (CI) | Hit 2048 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **sft-base-08b (SFT)** | 95.17% | 95.17% | 89.14% | 49.22% | 31.83% | 49.98% | 15 |
| **sft-wsp-08b (SFT)** | 94.12% | 94.12% | 87.33% | 48.05% | 31.52% | 48.63% | 20 |
| `qwen/qwen3.5-9b (OpenRouter)` | 99.40% | 99.40% | 99.10% | 56.34% | 38.61% | 59.29% | - |
| `qwen/qwen3-vl-8b-instruct (OpenRouter)` | 97.29% | 97.29% | 96.38% | 54.92% | 36.35% | 56.81% | - |
| `nvidia/nemotron-3-nano-30b-a3b (OpenRouter)` | 99.70% | 99.70% | 98.64% | 53.45% | 35.44% | 54.68% | - |
| `mistralai/ministral-8b-2512 (OpenRouter)` | 62.59% | 99.40% | 62.29% | 28.39% | 27.00% | 28.94% | - |
| `RikiyaT/Qwen3.5-0.8B-weight-space-programming (L4)` | 82.81% | 94.42% | 76.32% | 36.04% | 14.18% | 37.30% | - |
| `occ-ai/Qwen3.5-0.8B-Unloop (L4)` | 78.88% | 80.84% | 72.25% | 36.29% | 13.12% | 38.35% | - |

## By Modality — Leaf Acc (CS) / Strict Schema / Hit-2048

| Model | Text (500) | Image (105) | Audio (58) |
|---|---:|---:|---:|
| **sft-base-08b (SFT)** | 81.60% / 96.40% / 1 | 43.96% / 70.48% / 4 | 9.58% / 60.34% / 10 |
| **sft-wsp-08b (SFT)** | 81.02% / 96.20% / 1 | 39.90% / 66.67% / 3 | 11.07% / 48.28% / 16 |
| `qwen/qwen3.5-9b (OpenRouter)` | 85.61% / 99.60% / - | 52.05% / 98.10% / - | 19.96% / 96.55% / - |
| `qwen/qwen3-vl-8b-instruct (OpenRouter)` | 82.90% / 99.40% / - | 56.55% / 96.19% / - | 13.22% / 70.69% / - |
| `nvidia/nemotron-3-nano-30b-a3b (OpenRouter)` | 83.48% / 99.80% / - | 49.73% / 93.33% / - | 15.27% / 98.28% / - |
| `mistralai/ministral-8b-2512 (OpenRouter)` | 62.80% / 78.80% / - | 11.43% / 18.10% / - | 0.00% / 0.00% / - |
| `RikiyaT/Qwen3.5-0.8B-weight-space-programming (L4)` | 55.41% / 74.80% / - | 37.65% / 83.81% / - | 6.61% / 75.86% / - |
| `occ-ai/Qwen3.5-0.8B-Unloop (L4)` | 50.91% / 68.60% / - | 43.02% / 86.67% / - | 7.40% / 77.59% / - |

## SFT Models by Schema Complexity (N = 663)

| Model | Complexity | N | Strict Parse | Strict Schema | Leaf Acc (CS) | Exact Match (CS) | Hit 2048 |
|---|---|---:|---:|---:|---:|---:|---:|
| **sft-base-08b** | medium | 211 | 99.05% | 99.05% | 76.49% | 48.34% | 1 |
| **sft-base-08b** | hard | 452 | 93.36% | 84.51% | 44.80% | 24.12% | 14 |
| **sft-wsp-08b** | medium | 211 | 98.58% | 98.58% | 75.89% | 48.82% | 2 |
| **sft-wsp-08b** | hard | 452 | 92.04% | 82.08% | 43.53% | 23.45% | 18 |
