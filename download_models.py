"""Idempotent model weight downloader.

Downloads all three VLM checkpoints into Models/vlm_models/.
Skips any model whose folder already contains a valid snapshot.

Usage:
    python scripts/download_models.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "Models" / "vlm_models"

# (HF repo ID, local folder name, sentinel file that proves full download)
MODELS = [
    (
        "llava-hf/llava-interleave-qwen-0.5b-hf",
        "LLaVA-Small",
        "model.safetensors",
    ),
    (
        "llava-hf/llava-1.5-7b-hf",
        "LLaVA-7B",
        "model-00003-of-00003.safetensors",
    ),
]


def already_downloaded(target_dir: Path, sentinel: str) -> bool:
    return (target_dir / sentinel).is_file()


def download_one(repo_id: str, folder_name: str, sentinel: str) -> None:
    target_dir = MODELS_DIR / folder_name
    if already_downloaded(target_dir, sentinel):
        print(f"[skip] {folder_name} already present at {target_dir}")
        return
    print(f"[download] {repo_id} -> {target_dir}")
    target_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id, local_dir=str(target_dir))
    print(f"[done]   {folder_name}")


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for repo_id, folder_name, sentinel in MODELS:
        try:
            download_one(repo_id, folder_name, sentinel)
        except Exception as exc:
            print(f"[error]  {folder_name}: {exc}", file=sys.stderr)
            return 1
    print("\nAll models ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
