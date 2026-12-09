# SOB Pre-Finetuning Baseline Benchmark Summary

## Run Metadata
- **Dataset**: `interfaze-ai/sob` (824-record stratified sample: 500 text, 209 image, 115 audio; `seed=42`)
- **GPU**: NVIDIA L4, 23034 MiB
- **Engine**: `vllm==0.34.0` (`torch==2.14.0+cu130`, `transformers==5.22.2`)
- **Decoding**: `bfloat16`, `temperature=0.0` (greedy), `max_tokens=2048`, `max_model_len=65536`, `enable_thinking=False`, unconstrained (no guided JSON)
- **Total Wall Time**: 521.8s (1.58 rec/s) | **Truncated Prompts**: 0 | **Total GT Leaves**: 13,963
- **Token Stats**: prompt min/med/max = 312/1738/60757; output min/med/max = 37/128/2048

## Overall Results

| Group | N | Strict Parse | Lenient Parse | Strict Schema | Lenient Schema | Leaf Acc (CS) | Exact Match (CS) | Leaf Acc (CI) | Exact Match (CI) | Median Latency | `<think>` | Hit 2048 Toks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3.5-0.8B` | 824 | 90.29% | 90.29% | 83.25% | 83.25% | 35.18% | 16.14% | 36.95% | 17.96% | 0.633s | 0 | 67 |

## Breakdown: `Qwen/Qwen3.5-0.8B`

### Per Modality

| Group | N | Strict Parse | Lenient Parse | Strict Schema | Lenient Schema | Leaf Acc (CS) | Exact Match (CS) | Leaf Acc (CI) | Exact Match (CI) | Median Latency | `<think>` | Hit 2048 Toks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| text | 500 | 97.20% | 97.20% | 90.60% | 90.60% | 67.83% | 24.20% | 69.40% | 27.20% | 0.633s | 0 | 9 |
| image | 209 | 92.82% | 92.82% | 87.56% | 87.56% | 40.16% | 5.74% | 42.30% | 5.74% | 0.633s | 0 | 9 |
| audio | 115 | 55.65% | 55.65% | 43.48% | 43.48% | 4.32% | 0.00% | 5.71% | 0.00% | 0.633s | 0 | 49 |

### Per Schema Complexity

| Group | N | Strict Parse | Lenient Parse | Strict Schema | Lenient Schema | Leaf Acc (CS) | Exact Match (CS) | Leaf Acc (CI) | Exact Match (CI) | Median Latency | `<think>` | Hit 2048 Toks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| medium | 222 | 96.40% | 96.40% | 95.95% | 95.95% | 61.59% | 31.53% | 63.96% | 35.14% | 0.633s | 0 | 6 |
| hard | 602 | 88.04% | 88.04% | 78.57% | 78.57% | 32.54% | 10.47% | 34.25% | 11.63% | 0.633s | 0 | 61 |

### Per Question Difficulty (Text Only)

| Group | N | Strict Parse | Lenient Parse | Strict Schema | Lenient Schema | Leaf Acc (CS) | Exact Match (CS) | Leaf Acc (CI) | Exact Match (CI) | Median Latency | `<think>` | Hit 2048 Toks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| easy | 150 | 98.00% | 98.00% | 91.33% | 91.33% | 68.46% | 18.67% | 70.25% | 22.00% | 0.633s | 0 | 2 |
| medium | 250 | 96.80% | 96.80% | 91.20% | 91.20% | 67.53% | 26.80% | 69.13% | 30.40% | 0.633s | 0 | 5 |
| hard | 100 | 97.00% | 97.00% | 88.00% | 88.00% | 67.41% | 26.00% | 68.53% | 27.00% | 0.633s | 0 | 2 |
