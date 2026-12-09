# SOB Unlooped Qwen3.5-0.8B Evaluation vs Base Baseline

Settings: `interfaze-ai/sob` 824-record stratified sample (`seed=42`), NVIDIA L4 (`bfloat16`, `vllm`), `temperature=0.0`, `max_tokens=2048`, `max_model_len=65536`, `enable_thinking=False`, unconstrained (no guided JSON).

## Overall Results

| Model | Slice | N | Strict Parse | Lenient Parse | Strict Schema | Lenient Schema | Leaf Acc (CS) | Exact Match (CS) | Leaf Acc (CI) | Exact Match (CI) | Med Latency | `<think>` | Hit 2048 Toks | Truncated |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3.5-0.8B` (base) | overall | 824 | 90.29% | 90.29% | 83.25% | 83.25% | 35.18% | 16.14% | 36.95% | 17.96% | 0.633s | 0 | 67 | 0 |
| `RikiyaT/Qwen3.5-0.8B-weight-space-programming` | overall | 824 | 84.22% | 93.57% | 76.70% | 85.80% | 31.83% | 12.01% | 33.52% | 13.59% | 0.567s | 0 | 22 | 0 |
| `occ-ai/Qwen3.5-0.8B-Unloop` | overall | 824 | 81.67% | 83.25% | 72.94% | 74.51% | 32.16% | 10.92% | 34.45% | 12.14% | 0.558s | 0 | 6 | 0 |

## By Modality

| Model | Slice | N | Strict Parse | Lenient Parse | Strict Schema | Lenient Schema | Leaf Acc (CS) | Exact Match (CS) | Leaf Acc (CI) | Exact Match (CI) | Med Latency | `<think>` | Hit 2048 Toks | Truncated |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3.5-0.8B` (base) | text | 500 | 97.20% | 97.20% | 90.60% | 90.60% | 67.83% | 24.20% | 69.40% | 27.20% | 0.633s | 0 | 9 | 0 |
| `RikiyaT/Qwen3.5-0.8B-weight-space-programming` | text | 500 | 79.80% | 95.20% | 74.80% | 89.80% | 55.41% | 18.20% | 56.70% | 20.80% | 0.567s | 0 | 4 | 0 |
| `occ-ai/Qwen3.5-0.8B-Unloop` | text | 500 | 73.60% | 76.20% | 68.60% | 71.20% | 50.91% | 17.00% | 52.63% | 19.00% | 0.558s | 0 | 3 | 0 |
| `Qwen/Qwen3.5-0.8B` (base) | image | 209 | 92.82% | 92.82% | 87.56% | 87.56% | 40.16% | 5.74% | 42.30% | 5.74% | 0.633s | 0 | 9 | 0 |
| `RikiyaT/Qwen3.5-0.8B-weight-space-programming` | image | 209 | 94.74% | 94.74% | 86.12% | 86.12% | 37.21% | 3.83% | 39.38% | 3.83% | 0.567s | 0 | 2 | 0 |
| `occ-ai/Qwen3.5-0.8B-Unloop` | image | 209 | 94.26% | 94.26% | 84.69% | 84.69% | 39.30% | 2.39% | 41.95% | 2.39% | 0.558s | 0 | 1 | 0 |
| `Qwen/Qwen3.5-0.8B` (base) | audio | 115 | 55.65% | 55.65% | 43.48% | 43.48% | 4.32% | 0.00% | 5.71% | 0.00% | 0.633s | 0 | 49 | 0 |
| `RikiyaT/Qwen3.5-0.8B-weight-space-programming` | audio | 115 | 84.35% | 84.35% | 67.83% | 67.83% | 7.02% | 0.00% | 8.32% | 0.00% | 0.567s | 0 | 16 | 0 |
| `occ-ai/Qwen3.5-0.8B-Unloop` | audio | 115 | 93.91% | 93.91% | 70.43% | 70.43% | 8.41% | 0.00% | 10.59% | 0.00% | 0.558s | 0 | 2 | 0 |

## By Schema Complexity

| Model | Slice | N | Strict Parse | Lenient Parse | Strict Schema | Lenient Schema | Leaf Acc (CS) | Exact Match (CS) | Leaf Acc (CI) | Exact Match (CI) | Med Latency | `<think>` | Hit 2048 Toks | Truncated |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3.5-0.8B` (base) | medium | 222 | 96.40% | 96.40% | 95.95% | 95.95% | 61.59% | 31.53% | 63.96% | 35.14% | 0.633s | 0 | 6 | 0 |
| `RikiyaT/Qwen3.5-0.8B-weight-space-programming` | medium | 222 | 82.88% | 94.59% | 82.43% | 94.14% | 53.00% | 27.03% | 56.07% | 30.18% | 0.567s | 0 | 3 | 0 |
| `occ-ai/Qwen3.5-0.8B-Unloop` | medium | 222 | 73.42% | 75.68% | 72.97% | 75.23% | 44.79% | 22.52% | 48.19% | 25.23% | 0.558s | 0 | 2 | 0 |
| `Qwen/Qwen3.5-0.8B` (base) | hard | 602 | 88.04% | 88.04% | 78.57% | 78.57% | 32.54% | 10.47% | 34.25% | 11.63% | 0.633s | 0 | 61 | 0 |
| `RikiyaT/Qwen3.5-0.8B-weight-space-programming` | hard | 602 | 84.72% | 93.19% | 74.58% | 82.72% | 29.71% | 6.48% | 31.26% | 7.48% | 0.567s | 0 | 19 | 0 |
| `occ-ai/Qwen3.5-0.8B-Unloop` | hard | 602 | 84.72% | 86.05% | 72.92% | 74.25% | 30.90% | 6.64% | 33.08% | 7.31% | 0.558s | 0 | 4 | 0 |

## By Question Difficulty (Text Only)

| Model | Slice | N | Strict Parse | Lenient Parse | Strict Schema | Lenient Schema | Leaf Acc (CS) | Exact Match (CS) | Leaf Acc (CI) | Exact Match (CI) | Med Latency | `<think>` | Hit 2048 Toks | Truncated |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3.5-0.8B` (base) | easy | 150 | 98.00% | 98.00% | 91.33% | 91.33% | 68.46% | 18.67% | 70.25% | 22.00% | 0.633s | 0 | 2 | 0 |
| `RikiyaT/Qwen3.5-0.8B-weight-space-programming` | easy | 150 | 84.00% | 94.67% | 80.67% | 90.67% | 56.99% | 14.67% | 58.42% | 18.00% | 0.567s | 0 | 1 | 0 |
| `occ-ai/Qwen3.5-0.8B-Unloop` | easy | 150 | 72.67% | 74.00% | 66.67% | 68.00% | 50.36% | 10.67% | 52.69% | 12.67% | 0.558s | 0 | 0 | 0 |
| `Qwen/Qwen3.5-0.8B` (base) | medium | 250 | 96.80% | 96.80% | 91.20% | 91.20% | 67.53% | 26.80% | 69.13% | 30.40% | 0.633s | 0 | 5 | 0 |
| `RikiyaT/Qwen3.5-0.8B-weight-space-programming` | medium | 250 | 78.80% | 95.60% | 72.40% | 89.20% | 55.29% | 20.00% | 56.29% | 22.80% | 0.567s | 0 | 3 | 0 |
| `occ-ai/Qwen3.5-0.8B-Unloop` | medium | 250 | 74.40% | 77.20% | 69.20% | 72.00% | 51.03% | 20.40% | 52.43% | 22.80% | 0.558s | 0 | 2 | 0 |
| `Qwen/Qwen3.5-0.8B` (base) | hard | 100 | 97.00% | 97.00% | 88.00% | 88.00% | 67.41% | 26.00% | 68.53% | 27.00% | 0.633s | 0 | 2 | 0 |
| `RikiyaT/Qwen3.5-0.8B-weight-space-programming` | hard | 100 | 76.00% | 95.00% | 72.00% | 90.00% | 52.88% | 19.00% | 54.63% | 20.00% | 0.567s | 0 | 0 | 0 |
| `occ-ai/Qwen3.5-0.8B-Unloop` | hard | 100 | 73.00% | 77.00% | 70.00% | 74.00% | 51.60% | 18.00% | 53.04% | 19.00% | 0.558s | 0 | 1 | 0 |

## Run Wall Times & Token Stats

- `RikiyaT/Qwen3.5-0.8B-weight-space-programming`: wall_time=467.57s | prompt_tokens min/med/max=[312, 1738, 60757] | output_tokens min/med/max=[38, 128, 2048]
- `occ-ai/Qwen3.5-0.8B-Unloop`: wall_time=460.09s | prompt_tokens min/med/max=[312, 1738, 60757] | output_tokens min/med/max=[37, 125, 2048]
