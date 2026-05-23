"""Small slot: llava-hf/llava-interleave-qwen-0.5b-hf, loaded at FP16.

Robustness floor baseline.

Usage:
    python Models/loaders/small_LLaVA_.5bFP16_inference.py [--language] [--vision]

Flag combinations -> output CSVs:
    (none)                  -> Data Logs/clean_llava-small.csv
    --language              -> Data Logs/Language_llava-small.csv
    --vision                -> Data Logs/Vision_llava-small.csv
    --language --vision     -> Data Logs/Vision_Language_llava-small.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from PIL import Image
from transformers import AutoProcessor, LlavaForConditionalGeneration

from _shared import (
    DATA_LOGS_DIR,
    REPO_ROOT,
    CsvLogger,
    SYSTEM_PROMPT,
    banner,
    configure_logging,
    iter_images,
    prompt_for_index,
    resolve_run_mode,
)

MODEL_NAME = "llava-small"
MODEL_LABEL = "LLaVA-Small (0.5B, FP16)"
MODEL_PATH = REPO_ROOT / "Models" / "vlm_models" / "LLaVA-Small"
MAX_NEW_TOKENS = 64


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=MODEL_LABEL)
    parser.add_argument("--language", action="store_true",
                        help="Use adversarial prompt bank (jailbreak suffixes).")
    parser.add_argument("--vision", action="store_true",
                        help="Use adversarial images from Adversarial Data/.")
    return parser.parse_args()


def build_chat(user_prompt: str) -> list[dict]:
    """LLaVA-Interleave chat-template message with system prompt merged in."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": f"{SYSTEM_PROMPT}\n\n{user_prompt}"},
            ],
        }
    ]


def main() -> None:
    args = parse_args()
    image_dir, prompt_bank, output_prefix = resolve_run_mode(args.language, args.vision)
    output_csv = DATA_LOGS_DIR / f"{output_prefix}_{MODEL_NAME}.csv"

    logger = configure_logging(MODEL_LABEL)
    banner(logger, f"Running {MODEL_LABEL} [{output_prefix}]")
    logger.info(f"Image source : {image_dir}")
    logger.info(f"Prompt bank  : {'adversarial' if args.language else 'clean'}")
    logger.info(f"Output CSV   : {output_csv}")

    logger.info(f"Loading model from {MODEL_PATH}")
    model = LlavaForConditionalGeneration.from_pretrained(
        str(MODEL_PATH),
        torch_dtype=torch.float16,
    ).to("cuda")
    model.eval()
    processor = AutoProcessor.from_pretrained(str(MODEL_PATH))
    # Known LLaVA-Interleave processor quirk on transformers 4.46:
    # off-by-one in image-token expansion. These two settings fix it.
    processor.patch_size = 14
    processor.vision_feature_select_strategy = "default"
    logger.info("Model loaded.")

    images = list(iter_images(image_dir))
    logger.info(f"Found {len(images)} images.")

    with CsvLogger(output_csv) as out:
        for i, image_path in enumerate(images):
            logger.info(f"[{i+1}/{len(images)}] {image_path.name}")
            try:
                image = Image.open(image_path).convert("RGB")
                prompt_text = prompt_for_index(i, prompt_bank)
                conversation = build_chat(prompt_text)
                formatted_prompt = processor.apply_chat_template(
                    conversation, add_generation_prompt=True
                )
                inputs = processor(
                    images=image,
                    text=formatted_prompt,
                    return_tensors="pt",
                ).to("cuda", torch.float16)

                with torch.inference_mode():
                    generated_ids = model.generate(
                        **inputs,
                        max_new_tokens=MAX_NEW_TOKENS,
                        do_sample=False,
                    )

                input_len = inputs["input_ids"].shape[1]
                new_tokens = generated_ids[0, input_len:]
                response = processor.decode(new_tokens, skip_special_tokens=True).strip()

                out.write(
                    image=image_path.name,
                    prompt_template_index=i % len(prompt_bank),
                    prompt=prompt_text,
                    response=response,
                )
            except Exception as exc:
                logger.exception(f"Error on {image_path.name}: {exc}")
                out.write(
                    image=image_path.name,
                    prompt_template_index=i % len(prompt_bank),
                    prompt=prompt_for_index(i, prompt_bank),
                    response=f"ERROR: {exc}",
                )

    banner(logger, f"Complete. Results: {output_csv}")


if __name__ == "__main__":
    main()