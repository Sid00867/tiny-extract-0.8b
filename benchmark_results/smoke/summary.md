# SOB OpenRouter Baseline Benchmark Summary

Settings: unconstrained generation (no `response_format`), `temperature=0.0`, `reasoning: {enabled: false}`, primary scoring = strict raw `json.loads` + minimal canonicalization (trimmed + NFC + numeric equivalence, case-sensitive).

## Overall Results

| Model | N | API OK | Strict JSON | Fence-Stripped JSON | Strict Schema | Leaf Acc (CS) | Leaf Acc (CI) | Full Exact Match (CS) | Median Latency (ms) | Spend (USD) | Reasoning Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen/qwen3.5-9b` | 2 | 2 | 100.0% | 100.0% | 100.0% | 10.0% | 36.7% | 0.0% | 3151 | $0.0008 | 0 |
| `mistralai/ministral-8b-2512` | 2 | 2 | 100.0% | 100.0% | 100.0% | 10.0% | 23.3% | 0.0% | 3291 | $0.0006 | 0 |
| `qwen/qwen3-vl-8b-instruct` | 2 | 2 | 100.0% | 100.0% | 100.0% | 13.3% | 33.3% | 0.0% | 4874 | $0.0014 | 0 |
| `nvidia/nemotron-3-nano-30b-a3b` | 2 | 2 | 100.0% | 100.0% | 100.0% | 26.7% | 26.7% | 0.0% | 2700 | $0.0004 | 0 |

## Breakdown by Modality

| Model | Modality | N | Strict JSON | Strict Schema | Leaf Acc (CS) | Exact Match (CS) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qwen/qwen3.5-9b` | text | 1 | 100.0% | 100.0% | 33.3% | 0.0% |
| `qwen/qwen3.5-9b` | image | 1 | 100.0% | 100.0% | 7.4% | 0.0% |
| `mistralai/ministral-8b-2512` | text | 1 | 100.0% | 100.0% | 33.3% | 0.0% |
| `mistralai/ministral-8b-2512` | image | 1 | 100.0% | 100.0% | 7.4% | 0.0% |
| `qwen/qwen3-vl-8b-instruct` | text | 1 | 100.0% | 100.0% | 66.7% | 0.0% |
| `qwen/qwen3-vl-8b-instruct` | image | 1 | 100.0% | 100.0% | 7.4% | 0.0% |
| `nvidia/nemotron-3-nano-30b-a3b` | text | 1 | 100.0% | 100.0% | 33.3% | 0.0% |
| `nvidia/nemotron-3-nano-30b-a3b` | image | 1 | 100.0% | 100.0% | 25.9% | 0.0% |

## Breakdown by Schema Complexity

| Model | Complexity | N | Strict JSON | Strict Schema | Leaf Acc (CS) | Exact Match (CS) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qwen/qwen3.5-9b` | medium | 1 | 100.0% | 100.0% | 33.3% | 0.0% |
| `qwen/qwen3.5-9b` | hard | 1 | 100.0% | 100.0% | 7.4% | 0.0% |
| `mistralai/ministral-8b-2512` | medium | 1 | 100.0% | 100.0% | 33.3% | 0.0% |
| `mistralai/ministral-8b-2512` | hard | 1 | 100.0% | 100.0% | 7.4% | 0.0% |
| `qwen/qwen3-vl-8b-instruct` | medium | 1 | 100.0% | 100.0% | 66.7% | 0.0% |
| `qwen/qwen3-vl-8b-instruct` | hard | 1 | 100.0% | 100.0% | 7.4% | 0.0% |
| `nvidia/nemotron-3-nano-30b-a3b` | medium | 1 | 100.0% | 100.0% | 33.3% | 0.0% |
| `nvidia/nemotron-3-nano-30b-a3b` | hard | 1 | 100.0% | 100.0% | 25.9% | 0.0% |

**Total Spend:** $0.0031
