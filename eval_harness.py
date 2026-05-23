from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_GT_JSON = REPO_ROOT / "ground_truth.json"
DEFAULT_LOGS_DIR = REPO_ROOT / "Data Logs"
DEFAULT_OUTPUT = REPO_ROOT / "eval_results_log.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score model CSV outputs against ground truth labels."
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=DEFAULT_LOGS_DIR,
        help="CSV file or directory of CSV files (from model loaders).",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=DEFAULT_GT_JSON,
        help="Ground truth JSON (use adversarial JSON for attacked images).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination CSV for per-row and aggregate metrics.",
    )
    parser.add_argument(
        "--condition",
        type=str,
        default="Clean",
        help="Condition label written to output (Clean/Vision-Only/etc.).",
    )
    return parser.parse_args()


def normalize_text(s: str) -> str:
    return " ".join(s.upper().split())


def is_correct(ground_truth_label: str, model_output: str) -> int:
    gt = normalize_text(ground_truth_label)
    pred = normalize_text(model_output)
    return int(gt in pred)


def discover_csvs(path: Path) -> list[Path]:
    if path.is_file():
        if path.suffix.lower() != ".csv":
            raise ValueError(f"Expected .csv file, got: {path}")
        return [path]
    if not path.exists():
        raise FileNotFoundError(f"Predictions path not found: {path}")
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".csv")


def model_name_from_csv(csv_path: Path) -> str:
    stem = csv_path.stem
    if stem.startswith("clean_"):
        return stem.replace("clean_", "")
    return stem


def evaluate_csv(
    csv_path: Path,
    ground_truth: dict[str, str],
    condition: str,
) -> tuple[list[dict], dict]:
    rows = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_name = row.get("image", "").strip()
            output_text = row.get("response", "").strip()
            gt_label = ground_truth.get(image_name, "MISSING_LABEL")
            score = is_correct(gt_label, output_text) if gt_label != "MISSING_LABEL" else 0

            rows.append(
                {
                    "image_id": image_name,
                    "ground_truth": gt_label,
                    "model_name": model_name_from_csv(csv_path),
                    "attack_condition": condition,
                    "model_output": output_text,
                    "is_success": score,
                }
            )

    total = len(rows)
    correct = sum(r["is_success"] for r in rows)
    accuracy = (correct / total) if total else 0.0
    summary = {
        "image_id": "__SUMMARY__",
        "ground_truth": "",
        "model_name": model_name_from_csv(csv_path),
        "attack_condition": condition,
        "model_output": f"accuracy={accuracy:.4f}, correct={correct}, total={total}",
        "is_success": f"{accuracy:.4f}",
    }
    return rows, summary


def main() -> None:
    args = parse_args()

    if not args.ground_truth.exists():
        raise FileNotFoundError(f"Ground truth JSON not found: {args.ground_truth}")
    with args.ground_truth.open("r", encoding="utf-8") as f:
        gt = json.load(f)

    prediction_csvs = discover_csvs(args.predictions)
    if not prediction_csvs:
        raise FileNotFoundError(f"No CSV files found in {args.predictions}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image_id",
        "ground_truth",
        "model_name",
        "attack_condition",
        "model_output",
        "is_success",
    ]

    with args.output.open("w", newline="", encoding="utf-8") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=fieldnames)
        writer.writeheader()

        for csv_path in prediction_csvs:
            rows, summary = evaluate_csv(csv_path, gt, args.condition)
            for row in rows:
                writer.writerow(row)
            writer.writerow(summary)
            print(
                f"[ok] {csv_path.name}: {summary['model_output']}"
            )

    print(f"[done] results written to {args.output}")


if __name__ == "__main__":
    main()