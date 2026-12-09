# SOB v2 GRPO Results (Held-Out 663 Records)

Model: `sft-v2-grpo-08b` | Engine: `vllm` | Wall: `117.1s` | Greedy decode (`max_new_tokens=3072`)

## Overall (N = 663)

| Strict Parse | Lenient Parse | Strict Schema | Leaf Acc (CS) | Exact Match (CS) | Leaf Acc (CI) | Hit Max Tok |
|---:|---:|---:|---:|---:|---:|---:|
| 96.08% | 96.08% | 93.21% | 52.29% | 38.16% | 52.89% | 18 |

## By Modality

| Modality | N | Strict Parse | Strict Schema | Leaf Acc (CS) | Exact Match (CS) | Hit Max Tok |
|---|---:|---:|---:|---:|---:|---:|
| text | 500 | 100.00% | 98.20% | 85.18% | 49.60% | 0 |
| image | 105 | 91.43% | 83.81% | 48.49% | 4.76% | 2 |
| audio | 58 | 70.69% | 67.24% | 10.15% | 0.00% | 16 |
