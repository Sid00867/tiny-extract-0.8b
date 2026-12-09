# SOB v2 SFT Results (Held-Out 663 Records)

Model: `sft-v2-base-08b` | Engine: `transformers` | Greedy decode (`max_new_tokens=3072`)

## Overall (N = 663)

| Strict Parse | Lenient Parse | Strict Schema | Leaf Acc (CS) | Exact Match (CS) | Leaf Acc (CI) | Hit Max Tok |
|---:|---:|---:|---:|---:|---:|---:|
| 95.32% | 95.32% | 92.16% | 51.94% | 37.86% | 52.52% | 24 |

## By Modality

| Modality | N | Strict Parse | Strict Schema | Leaf Acc (CS) | Exact Match (CS) | Hit Max Tok |
|---|---:|---:|---:|---:|---:|---:|
| text | 500 | 100.00% | 97.80% | 85.02% | 49.40% | 0 |
| image | 105 | 92.38% | 84.76% | 48.20% | 3.81% | 1 |
| audio | 58 | 60.34% | 56.90% | 9.45% | 0.00% | 23 |
