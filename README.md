# COM-S-6730 — Cross-Modal Synergy and Adversarial Fragility in Quantized Edge VLMs

Adversarial robustness testing of three LLaVA-family vision-language models on traffic-sign reasoning. See the project proposal doc for the research question.

## Model lineup

| Role       | Checkpoint                                     | Precision | ~VRAM   |
|------------|------------------------------------------------|-----------|---------|
| Small      | `llava-hf/llava-interleave-qwen-0.5b-hf`       | FP16      | ~1.7 GB |
| Medium     | `llava-hf/llava-1.5-7b-hf` (quantized)         | Int4 NF4  | ~4.5 GB |
| Large      | `llava-hf/llava-1.5-7b-hf`                     | FP16      | ~14 GB  |

Medium and Large share the same checkpoint on disk. Quantization happens at load time via `bitsandbytes`.

## Prerequisites

- Windows 10/11 (the setup script is PowerShell; see notes for Linux)
- NVIDIA GPU with Blackwell or earlier architecture (sm_89+)
- NVIDIA driver supporting CUDA 12.8 runtime
- Python 3.11 available via `py -3.11` (install with `py install 3.11`)
- ~25 GB free disk for model weights

## Setup (first time on a fresh clone)

From the repo root, in PowerShell:

```powershell
.\setup.ps1
```

This script is idempotent — rerun it any time. It will:

1. Check Python 3.11 is installed
2. Create `.venv` if missing
3. Activate `.venv`
4. Install PyTorch with CUDA 12.8 support
5. Install pinned deps from `requirements.txt`
6. Download all three VLM checkpoints (skips any already present)
7. Print a GPU sanity check

If PowerShell blocks script execution, run once:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

## Running inference

After `setup.ps1` completes, activate the venv (every new shell) and run any of the three loaders:

```powershell
.\.venv\Scripts\Activate.ps1
python Models\loaders\small_LLaVA_.5bFP16_inference_clean.py
python Models\loaders\medium_LLaVA_7bInt4_inference_clean.py
python Models\loaders\large_LLaVA_7bFP16_inference_clean.py
```

Each script:
- Reads 50 images from `Clean Data/`
- Cycles through 5 prompt templates (rotating per image)
- Writes results to `Data Logs/clean_<model>.csv`

## Project structure

```
com-s-6730/
├── .venv/                         (gitignored)
├── .gitignore
├── requirements.txt
├── setup.ps1
├── README.md
├── Clean Data/                    50 curated BDD100K/Mapillary images
├── Data Logs/                     (gitignored, populated by loaders)
├── Models/
│   ├── vlm_models/                (gitignored, populated by setup)
│   │   ├── LLaVA-Small/
│   │   └── LLaVA-7B/
│   └── loaders/
│       ├── _shared.py             prompts, wordbank, CSV helper
│       ├── small_LLaVA_.5bFP16_inference_clean.py
│       ├── medium_LLaVA_7bInt4_inference_clean.py
│       └── large_LLaVA_7bFP16_inference_clean.py
└── scripts/
    └── download_models.py
```

## Adversarial image generation (Sprint 2)

Generate attacked variants of `Clean Data/` with FGSM, PGD, or a checkerboard patch:

```powershell
.\.venv\Scripts\Activate.ps1
python scripts\generate_attacks.py --attack pgd --steps 10 --epsilon 0.03137 --alpha 0.00784 --write-json
```

This creates attacked images in `adversarial_images/` and (with `--write-json`) writes
`ground_truth_adversarial.json` keyed to attacked filenames.

Quick smoke test (first 5 images only):

```powershell
python scripts\generate_attacks.py --attack fgsm --limit 5
```

Patch attack example:

```powershell
python scripts\generate_attacks.py --attack patch --patch-ratio 0.2
```

## Evaluation harness

`eval_harness.py` now scores model output CSVs directly (from `Data Logs/`) against a
ground truth JSON:

```powershell
python eval_harness.py --predictions "Data Logs" --ground-truth ground_truth.json --condition Clean
python eval_harness.py --predictions "Data Logs" --ground-truth ground_truth_adversarial.json --condition Vision-Only
```

Output is written to `eval_results_log.csv` with per-image rows and per-model summary rows.

## Troubleshooting

**`py -3.11` not found:** run `py install 3.11` (Python Install Manager), or download from python.org.

**`torch.cuda.is_available()` is False:** verify `nvidia-smi` shows your GPU and CUDA >= 12.8. The cu128 wheel is required for sm_120 (Blackwell).

**`Image features and image tokens do not match`:** if this appears in a new script, set `processor.patch_size = 14` and `processor.vision_feature_select_strategy = "default"` after `AutoProcessor.from_pretrained(...)`. This is a known HF LLaVA quirk handled in the provided loaders.

**PowerShell blocks `.\setup.ps1`:** run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once.

**`Data Logs/` folder missing:** loaders create it on first run; nothing to do.
