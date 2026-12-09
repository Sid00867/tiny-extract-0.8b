$ErrorActionPreference = "Stop"

$colab = "C:\Users\Siddharth\AppData\Local\Packages\PythonSoftwareFoundation.Python.3.12_qbz5n2kfra8p0\LocalCache\local-packages\Python312\Scripts\colab.exe"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$outDir = Join-Path $root "sft_v2_results"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

function Assert-Ok($msg) {
    if ($LASTEXITCODE -ne 0) {
        throw "$msg (exit code $LASTEXITCODE)"
    }
}

try {
    Write-Host "=== 1. Provisioning Colab A100 (fallback L4) via --public-api ==="
    & $colab --public-api new -s sob_v2 --gpu A100
    if ($LASTEXITCODE -ne 0) {
        Write-Host "A100 unavailable via --public-api; trying L4..."
        & $colab --public-api new -s sob_v2 --gpu L4
        Assert-Ok "Failed to allocate A100 or L4 on Colab"
    }

    Start-Sleep -Seconds 5
    "!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader" | & $colab exec -s sob_v2
    Assert-Ok "GPU check failed"

    Write-Host "=== 2. Installing dependencies ==="
    & $colab install -s sob_v2 transformers accelerate datasets huggingface_hub safetensors sentencepiece protobuf jsonschema bitsandbytes
    Assert-Ok "Package installation failed"

    Write-Host "=== 3. Creating remote directories & uploading v2_data + script ==="
    "import os; os.makedirs('/content/sob_v2_data', exist_ok=True); os.makedirs('/content/sob_v2_sft/results', exist_ok=True)" | & $colab exec -s sob_v2
    Assert-Ok "Failed to create remote directories"

    & $colab upload -s sob_v2 (Join-Path $root "v2_data\train_v2.jsonl") "/content/sob_v2_data/train_v2.jsonl"
    Assert-Ok "Upload failed: train_v2.jsonl"
    & $colab upload -s sob_v2 (Join-Path $root "v2_data\val_v2.jsonl") "/content/sob_v2_data/val_v2.jsonl"
    Assert-Ok "Upload failed: val_v2.jsonl"
    & $colab upload -s sob_v2 (Join-Path $root "v2_data\test_663_resolved.jsonl") "/content/sob_v2_data/test_663_resolved.jsonl"
    Assert-Ok "Upload failed: test_663_resolved.jsonl"
    & $colab upload -s sob_v2 (Join-Path $root "colab_sft_v2_qwen35.py") "/content/colab_sft_v2_qwen35.py"
    Assert-Ok "Upload failed: colab_sft_v2_qwen35.py"

    Write-Host "=== 4. Running smoke -> 2-epoch SFT -> test_663 eval (--mode all) ==="
    $runPy = @'
import subprocess, sys
cmd = "set -o pipefail; python -u /content/colab_sft_v2_qwen35.py --mode all --data-dir /content/sob_v2_data --out-dir /content/sob_v2_sft 2>&1 | tee -a /content/sob_v2_sft/run.log"
rc = subprocess.run(["bash", "-lc", cmd]).returncode
if rc != 0:
    sys.exit(rc)
'@
    $runPy | & $colab exec -s sob_v2
    Assert-Ok "Training/eval run failed"

    Write-Host "=== 5. Archiving best/ checkpoint & downloading results ==="
    $tarPy = @'
import subprocess, sys
rc = subprocess.run(["tar", "-czf", "/content/sft_v2_best.tar.gz", "-C", "/content/sob_v2_sft/checkpoints/sft-v2-base-08b", "best"]).returncode
if rc != 0:
    sys.exit(rc)
'@
    $tarPy | & $colab exec -s sob_v2
    Assert-Ok "Checkpoint archive failed"

    $downloads = @(
        @("/content/sob_v2_sft/results/summary_663.md", (Join-Path $outDir "summary_663.md")),
        @("/content/sob_v2_sft/results/summary_663.json", (Join-Path $outDir "summary_663.json")),
        @("/content/sob_v2_sft/results/sft-v2-base-08b.jsonl", (Join-Path $outDir "sft-v2-base-08b.jsonl")),
        @("/content/sob_v2_sft/results/sft-v2-base-08b_train_meta.json", (Join-Path $outDir "sft-v2-base-08b_train_meta.json")),
        @("/content/sft_v2_best.tar.gz", (Join-Path $outDir "sft_v2_best.tar.gz"))
    )
    foreach ($pair in $downloads) {
        & $colab download -s sob_v2 $pair[0] $pair[1]
        Assert-Ok "Download failed: $($pair[0])"
    }

    Write-Host "=== DONE! Results saved to $outDir ==="
    Get-Content (Join-Path $outDir "summary_663.md")
}
finally {
    Write-Host "=== Stopping Colab session sob_v2 ==="
    & $colab stop -s sob_v2
}
