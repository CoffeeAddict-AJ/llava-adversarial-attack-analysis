# setup.ps1 — One-shot environment setup for the VLM adversarial robustness project.
#
# What this does:
#   1. Verifies Python 3.11 is installed (via `py` launcher)
#   2. Creates .venv if missing
#   3. Activates .venv
#   4. Installs PyTorch with CUDA 12.8 support (Blackwell sm_120 compatible)
#   5. Installs remaining pinned dependencies from requirements.txt
#   6. Downloads all 3 VLM checkpoints (skips if already present)
#   7. Runs a GPU sanity check
#
# Safe to re-run. Does nothing if already set up.
#
# Prereqs:
#   - Python 3.11 installed (run `py install 3.11` if the launcher is present)
#   - NVIDIA driver >= 560 with CUDA 12.8+ runtime support
#   - ~25 GB free disk space for model weights

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

Write-Host "=== COM-S-6730 Project Setup ===" -ForegroundColor Cyan
Write-Host "Project root: $ProjectRoot"

# -- Step 1: Python 3.11 check --
Write-Host "`n[1/6] Checking Python 3.11..." -ForegroundColor Cyan
try {
    $pyVersion = & py -3.11 --version 2>&1
    if ($pyVersion -notmatch "Python 3\.11") {
        throw "py -3.11 returned: $pyVersion"
    }
    Write-Host "  OK: $pyVersion"
} catch {
    Write-Host "  ERROR: Python 3.11 not available via 'py' launcher." -ForegroundColor Red
    Write-Host "  Install it with:  py install 3.11"
    Write-Host "  Or download from: https://www.python.org/downloads/release/python-3119/"
    exit 1
}

# -- Step 2: Create venv --
Write-Host "`n[2/6] Checking .venv..." -ForegroundColor Cyan
if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    Write-Host "  Creating .venv with Python 3.11..."
    py -3.11 -m venv .venv
} else {
    Write-Host "  OK: .venv already exists"
}

# -- Step 3: Activate --
Write-Host "`n[3/6] Activating .venv..." -ForegroundColor Cyan
& .\.venv\Scripts\Activate.ps1
$pyver = & python --version
Write-Host "  OK: $pyver"

# -- Step 4: Install torch with CUDA 12.8 --
Write-Host "`n[4/6] Installing PyTorch (CUDA 12.8, Blackwell-compatible)..." -ForegroundColor Cyan
$torchInstalled = & python -c "import torch; print(torch.__version__)" 2>$null
if ($LASTEXITCODE -eq 0 -and $torchInstalled -match "cu128") {
    Write-Host "  OK: torch already installed ($torchInstalled)"
} else {
    python -m pip install --upgrade pip setuptools wheel
    python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
}

# -- Step 5: Install remaining deps --
Write-Host "`n[5/6] Installing project dependencies..." -ForegroundColor Cyan
python -m pip install -r requirements.txt

# -- Step 6: Download models --
Write-Host "`n[6/6] Downloading models (skips any already present)..." -ForegroundColor Cyan
python scripts\download_models.py

# -- GPU sanity check --
Write-Host "`n=== GPU sanity check ===" -ForegroundColor Cyan
python -c @"
import torch
print('torch:', torch.__version__)
print('cuda available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('device:', torch.cuda.get_device_name(0))
    print('compute capability:', torch.cuda.get_device_capability(0))
    x = torch.randn(100,100).cuda(); y = x @ x
    print('cuda matmul:', y.device)
"@

Write-Host "`n=== Setup complete ===" -ForegroundColor Green
Write-Host "To run inference:"
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host "  python Models\loaders\small_LLaVA_.5bFP16_inference_clean.py"
Write-Host "  python Models\loaders\medium_LLaVA_7bInt4_inference_clean.py"
Write-Host "  python Models\loaders\large_LLaVA_7bFP16_inference_clean.py"
