<h1 align="center">tiny-extract-0.8b</h1>

<p align="center">
  Full-parameter SFT + lean GRPO post-training of <code>Qwen/Qwen3.5-0.8B</code> for multimodal structured JSON extraction.<br>
  Tested on 663 held-out records across text, image, and audio against the Structured Output Benchmark (SOB).<br>
  One 48 GB L40S GPU, under \$20 total compute, 100% text JSON parseability.
</p>

<p align="center">
  <a href="colab_sft_v2_qwen35.py"><b>SFT Script</b></a> &nbsp;·&nbsp;
  <a href="grpo_v2_qwen35.py"><b>GRPO Script</b></a> &nbsp;·&nbsp;
  <a href="sft_v2_results/summary_663.md"><b>SFT Results</b></a> &nbsp;·&nbsp;
  <a href="sft_v2_grpo_results/summary_663.md"><b>GRPO Results</b></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/spaces/JigsawStack/sob"><b>SOB Leaderboard</b></a>
  <br><sub>Base model: <code>Qwen/Qwen3.5-0.8B</code> · Post-training: Full LM SFT (2 epochs) + GRPO (100 steps)</sub>
</p>

## What we found

Small multimodal models (`0.8B`) can match frontier-tier structured JSON reliability on text, while audio remains the primary bottleneck.
We trained `Qwen/Qwen3.5-0.8B` with full-parameter SFT on curated text, image, and audio extraction data, then applied 100 steps of lean GRPO with a verifiable schema + leaf-accuracy reward, and evaluated on 663 held-out records (`500` text, `105` image, `58` audio).

- **SFT unlocks strong text extraction.** Two epochs of full-parameter SFT (`sft-v2-base-08b`) reach `95.32%` strict JSON parse and `92.16%` strict schema compliance overall, with `100.00%` strict parse and `85.02%` case-sensitive leaf accuracy on text.
- **GRPO improves every overall metric.** 100 steps of GRPO (`sft-v2-grpo-08b`) push strict parse to `96.08%` (`+0.76%`), strict schema to `93.21%` (`+1.05%`), leaf accuracy to `52.29%` (`+0.35%`), and exact match to `38.16%` (`+0.30%`), while cutting `max_new_tokens` truncations from `24` to `18`.
- **Audio benefits most from RL.** On held-out audio (`N = 58`), GRPO raises strict parse from `60.34%` to `70.69%` (`+10.35%`) and strict schema from `56.90%` to `67.24%` (`+10.34%`), reducing runaway generations (`23 -> 16`).
- **Lean compute budget.** SFT ran in ~2 hours and GRPO ran in 75 minutes total on a single `NVIDIA L40S` (48 GB), using `vLLM` colocate mode for rollouts and evaluation.

<table>
  <tr>
    <th>Stage</th>
    <th>Strict Parse</th>
    <th>Strict Schema</th>
    <th>Leaf Acc (CS)</th>
    <th>Exact Match (CS)</th>
    <th>Leaf Acc (CI)</th>
    <th>Hit Max Tok</th>
  </tr>
  <tr>
    <td><b>SFT (2 epochs)</b></td>
    <td align="right">95.32%</td>
    <td align="right">92.16%</td>
    <td align="right">51.94%</td>
    <td align="right">37.86%</td>
    <td align="right">52.52%</td>
    <td align="right">24</td>
  </tr>
  <tr>
    <td><b>SFT + GRPO (100 steps)</b></td>
    <td align="right"><b>96.08%</b></td>
    <td align="right"><b>93.21%</b></td>
    <td align="right"><b>52.29%</b></td>
    <td align="right"><b>38.16%</b></td>
    <td align="right"><b>52.89%</b></td>
    <td align="right"><b>18</b></td>
  </tr>
</table>

<sub>Held-out `test_663` (`500` text, `105` image, `58` audio), greedy decode (`max_new_tokens=3072`).</sub>

## How it works

1. **Data curation (`build_v2_splits.py`, `clean_v2_data.py`, `craft_audio_gemini.py`)**: Deduplicates, cleans, and balances multimodal schema-extraction pairs across text, image, and audio.
2. **Full-parameter SFT (`colab_sft_v2_qwen35.py`)**: Trains `Qwen/Qwen3.5-0.8B` (vision/audio encoders frozen, full LM unfrozen) for 2 epochs with cosine LR and per-modality validation tracking.
3. **Lean GRPO (`grpo_v2_qwen35.py`)**: Initializes from the SFT `best/` checkpoint and optimizes a verifiable reward combining JSON parseability, strict JSON-Schema compliance, and leaf-value accuracy (`G = 4` rollouts per prompt via `vLLM`).

## Reproduce

```bash
# 1. Full-parameter SFT + test_663 eval
python colab_sft_v2_qwen35.py --mode all

# 2. Lean GRPO post-training (from SFT best/) + vLLM test_663 eval
python grpo_v2_qwen35.py --mode train --max-train-minutes 75
python grpo_v2_qwen35.py --mode eval
```

## License

Code is MIT ([LICENSE](LICENSE)). Base model weights (`Qwen/Qwen3.5-0.8B`) follow the Qwen license.
