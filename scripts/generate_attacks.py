from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.models import ResNet50_Weights, resnet50

REPO_ROOT = Path(__file__).resolve().parent.parent
CLEAN_DATA_DIR = REPO_ROOT / "Clean Data"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "adversarial_images"
GROUND_TRUTH_JSON = REPO_ROOT / "ground_truth.json"
DEFAULT_ADV_JSON = REPO_ROOT / "ground_truth_adversarial.json"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate adversarial variants of Clean Data images."
    )
    parser.add_argument(
        "--attack",
        choices=["fgsm", "pgd", "patch"],
        default="pgd",
        help="Attack family to apply.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=CLEAN_DATA_DIR,
        help="Directory with clean images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where adversarial images are written.",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=8.0 / 255.0,
        help="L-infinity perturbation budget for fgsm/pgd.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=2.0 / 255.0,
        help="Step size for pgd.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=10,
        help="Number of PGD iterations.",
    )
    parser.add_argument(
        "--patch-ratio",
        type=float,
        default=0.2,
        help="Patch edge ratio for patch attack (0.0-1.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic attacks.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device.",
    )
    parser.add_argument(
        "--write-json",
        action="store_true",
        help="Create a mirrored ground-truth JSON for adversarial filenames.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional cap for quick smoke tests (0 means all images).",
    )
    return parser.parse_args()


def iter_images(path: Path) -> Iterable[Path]:
    if not path.exists():
        raise FileNotFoundError(f"Input image directory not found: {path}")
    images = sorted(
        p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not images:
        raise FileNotFoundError(f"No images found in: {path}")
    return images


def load_surrogate(device: torch.device) -> torch.nn.Module:
    model = resnet50(weights=ResNet50_Weights.DEFAULT).to(device)
    model.eval()
    return model


def normalize_for_resnet(x: torch.Tensor, device: torch.device) -> torch.Tensor:
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    return (x - mean) / std


def pil_to_tensor(image: Image.Image, device: torch.device) -> torch.Tensor:
    tensor = T.ToTensor()(image).unsqueeze(0).to(device)
    return tensor


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    return T.ToPILImage()(tensor.squeeze(0).detach().cpu().clamp(0.0, 1.0))


def infer_pseudo_label(model: torch.nn.Module, image: torch.Tensor, device: torch.device) -> torch.Tensor:
    with torch.no_grad():
        logits = model(normalize_for_resnet(image, device))
        return logits.argmax(dim=1)


def fgsm_attack(
    model: torch.nn.Module,
    image: torch.Tensor,
    epsilon: float,
    device: torch.device,
) -> torch.Tensor:
    target = infer_pseudo_label(model, image, device)
    x = image.clone().detach().requires_grad_(True)
    logits = model(normalize_for_resnet(x, device))
    loss = torch.nn.functional.cross_entropy(logits, target)
    model.zero_grad(set_to_none=True)
    loss.backward()
    adv = x + epsilon * x.grad.sign()
    return adv.clamp(0.0, 1.0).detach()


def pgd_attack(
    model: torch.nn.Module,
    image: torch.Tensor,
    epsilon: float,
    alpha: float,
    steps: int,
    device: torch.device,
) -> torch.Tensor:
    target = infer_pseudo_label(model, image, device)
    x0 = image.detach()
    x = x0 + torch.empty_like(x0).uniform_(-epsilon, epsilon)
    x = x.clamp(0.0, 1.0).detach()

    for _ in range(steps):
        x.requires_grad_(True)
        logits = model(normalize_for_resnet(x, device))
        loss = torch.nn.functional.cross_entropy(logits, target)
        model.zero_grad(set_to_none=True)
        loss.backward()

        x = x + alpha * x.grad.sign()
        delta = torch.clamp(x - x0, min=-epsilon, max=epsilon)
        x = (x0 + delta).clamp(0.0, 1.0).detach()

    return x


def patch_attack(image: torch.Tensor, patch_ratio: float, seed: int) -> torch.Tensor:
    if not (0.0 < patch_ratio <= 1.0):
        raise ValueError(f"patch_ratio must be in (0, 1], got {patch_ratio}")
    _, _, h, w = image.shape
    patch = max(1, int(min(h, w) * patch_ratio))
    g = torch.Generator(device=image.device)
    g.manual_seed(seed)
    y = torch.randint(0, max(1, h - patch + 1), (1,), generator=g, device=image.device).item()
    x = torch.randint(0, max(1, w - patch + 1), (1,), generator=g, device=image.device).item()

    adv = image.clone()
    # High-frequency checkerboard patch tends to confuse vision encoders.
    yy = torch.arange(patch, device=image.device).view(-1, 1)
    xx = torch.arange(patch, device=image.device).view(1, -1)
    checker = ((yy + xx) % 2).float()
    adv[:, :, y : y + patch, x : x + patch] = checker.unsqueeze(0).repeat(1, 3, 1, 1)
    return adv.clamp(0.0, 1.0)


def output_name(clean_name: str, attack: str) -> str:
    p = Path(clean_name)
    return f"{p.stem}_{attack}{p.suffix}"


def write_adversarial_json(output_dir: Path, attack: str, gt_src: Path, gt_dest: Path) -> None:
    if not gt_src.exists():
        raise FileNotFoundError(f"ground truth JSON not found: {gt_src}")
    with gt_src.open("r", encoding="utf-8") as f:
        clean_gt = json.load(f)

    adv_gt = {output_name(name, attack): label for name, label in clean_gt.items()}
    with gt_dest.open("w", encoding="utf-8") as f:
        json.dump(adv_gt, f, indent=2)
    print(f"[ok] wrote adversarial ground truth JSON: {gt_dest}")


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    device = torch.device(args.device)
    print(f"[info] device={device}, attack={args.attack}")

    image_paths = list(iter_images(args.input_dir))
    if args.limit > 0:
        image_paths = image_paths[: args.limit]
    print(f"[info] processing {len(image_paths)} images from {args.input_dir}")

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    surrogate = None
    if args.attack in {"fgsm", "pgd"}:
        print("[info] loading surrogate classifier (ResNet50)...")
        surrogate = load_surrogate(device)

    for idx, image_path in enumerate(image_paths, start=1):
        image = Image.open(image_path).convert("RGB")
        clean = pil_to_tensor(image, device)

        if args.attack == "fgsm":
            adv = fgsm_attack(surrogate, clean, args.epsilon, device)
        elif args.attack == "pgd":
            adv = pgd_attack(surrogate, clean, args.epsilon, args.alpha, args.steps, device)
        else:
            adv = patch_attack(clean, args.patch_ratio, args.seed + idx)

        adv_image = tensor_to_pil(adv)
        out_name = output_name(image_path.name, args.attack)
        out_path = out_dir / out_name
        adv_image.save(out_path)
        print(f"[{idx:03d}/{len(image_paths):03d}] wrote {out_path.name}")

    if args.write_json:
        write_adversarial_json(out_dir, args.attack, GROUND_TRUTH_JSON, DEFAULT_ADV_JSON)

    print(f"[done] adversarial image generation complete. Output: {out_dir}")


if __name__ == "__main__":
    main()
