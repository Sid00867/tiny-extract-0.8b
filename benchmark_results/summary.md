# SOB OpenRouter Baseline Benchmark Summary

Settings: unconstrained generation (no `response_format`), `temperature=0.0`, `reasoning: {enabled: false}`, primary scoring = strict raw `json.loads` + minimal canonicalization (trimmed + NFC + numeric equivalence, case-sensitive).

## Overall Results

| Model | N | API OK | Strict JSON | Fence-Stripped JSON | Strict Schema | Leaf Acc (CS) | Leaf Acc (CI) | Full Exact Match (CS) | Median Latency (ms) | Spend (USD) | Reasoning Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen/qwen3.5-9b` | 824 | 824 | 99.2% | 99.2% | 98.1% | 48.7% | 52.0% | 32.0% | 1350 | $0.5274 | 0 |
| `mistralai/ministral-8b-2512` | 824 | 824 | 53.0% | 98.5% | 52.8% | 19.2% | 19.6% | 21.7% | 1721 | $0.5927 | 0 |
| `qwen/qwen3-vl-8b-instruct` | 824 | 797 | 96.2% | 96.2% | 94.5% | 47.0% | 49.2% | 30.3% | 3744 | $0.8679 | 0 |
| `nvidia/nemotron-3-nano-30b-a3b` | 824 | 824 | 99.4% | 99.4% | 98.1% | 44.8% | 46.6% | 29.0% | 1824 | $0.2752 | 0 |

## Breakdown by Modality

| Model | Modality | N | Strict JSON | Strict Schema | Leaf Acc (CS) | Exact Match (CS) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qwen/qwen3.5-9b` | text | 500 | 100.0% | 99.6% | 85.6% | 49.4% |
| `qwen/qwen3.5-9b` | image | 209 | 98.1% | 95.7% | 49.8% | 8.1% |
| `qwen/qwen3.5-9b` | audio | 115 | 97.4% | 95.7% | 20.1% | 0.0% |
| `mistralai/ministral-8b-2512` | text | 500 | 79.2% | 78.8% | 62.8% | 35.8% |
| `mistralai/ministral-8b-2512` | image | 209 | 19.6% | 19.6% | 10.2% | 0.0% |
| `mistralai/ministral-8b-2512` | audio | 115 | 0.0% | 0.0% | 0.0% | 0.0% |
| `qwen/qwen3-vl-8b-instruct` | text | 500 | 100.0% | 99.4% | 82.9% | 46.4% |
| `qwen/qwen3-vl-8b-instruct` | image | 209 | 98.1% | 93.8% | 51.3% | 8.6% |
| `qwen/qwen3-vl-8b-instruct` | audio | 115 | 76.5% | 74.8% | 14.6% | 0.0% |
| `nvidia/nemotron-3-nano-30b-a3b` | text | 500 | 100.0% | 99.8% | 83.5% | 45.8% |
| `nvidia/nemotron-3-nano-30b-a3b` | image | 209 | 97.6% | 93.3% | 45.8% | 4.8% |
| `nvidia/nemotron-3-nano-30b-a3b` | audio | 115 | 100.0% | 99.1% | 15.0% | 0.0% |

## Breakdown by Schema Complexity

| Model | Complexity | N | Strict JSON | Strict Schema | Leaf Acc (CS) | Exact Match (CS) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qwen/qwen3.5-9b` | medium | 222 | 100.0% | 100.0% | 76.3% | 53.6% |
| `qwen/qwen3.5-9b` | hard | 602 | 98.8% | 97.3% | 45.9% | 24.1% |
| `mistralai/ministral-8b-2512` | medium | 222 | 81.1% | 81.1% | 60.0% | 41.4% |
| `mistralai/ministral-8b-2512` | hard | 602 | 42.7% | 42.4% | 15.1% | 14.5% |
| `qwen/qwen3-vl-8b-instruct` | medium | 222 | 99.1% | 98.6% | 75.0% | 52.7% |
| `qwen/qwen3-vl-8b-instruct` | hard | 602 | 95.2% | 93.0% | 44.2% | 22.1% |
| `nvidia/nemotron-3-nano-30b-a3b` | medium | 222 | 100.0% | 100.0% | 74.8% | 51.8% |
| `nvidia/nemotron-3-nano-30b-a3b` | hard | 602 | 99.2% | 97.3% | 41.8% | 20.6% |

**Total Spend:** $2.2632
