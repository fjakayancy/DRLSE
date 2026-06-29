from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from src.drlse_lung.data import list_samples, load_sample
from src.drlse_lung.drlse import (
    DRLSEConfig,
    anatomical_lung_seed,
    bbox_seed,
    gt_eroded_seed,
    segment_lung,
    threshold_lung_seed,
)
from src.drlse_lung.metrics import dice_score, iou_score, precision_score, recall_score
from src.drlse_lung.visualization import save_mask, save_overlay


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DRLSE lung segmentation on MontgomerySet.")
    parser.add_argument("--data-root", default=r"G:\segmentation_data\MontgomerySet")
    parser.add_argument("--output-dir", default="runs/montgomery_drlse")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--max-side", type=int, default=768)
    parser.add_argument(
        "--init-mode",
        choices=["anatomical", "threshold", "gt_erode", "gt_bbox"],
        default="threshold",
    )
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--timestep", type=float, default=5.0)
    parser.add_argument("--mu", type=float, default=0.04)
    parser.add_argument("--lambda-weight", type=float, default=5.0)
    parser.add_argument("--alpha", type=float, default=-1.0)
    parser.add_argument("--epsilon", type=float, default=1.5)
    parser.add_argument("--sigma", type=float, default=3.0)
    parser.add_argument("--c0", type=float, default=2.0)
    parser.add_argument("--edge-weight", type=float, default=20.0)
    parser.add_argument("--no-clahe", action="store_true")
    parser.add_argument("--no-postprocess", action="store_true")
    return parser.parse_args()


def make_init_mask(mode: str, image: np.ndarray, gt_mask: np.ndarray) -> np.ndarray:
    if mode == "anatomical":
        return anatomical_lung_seed(image.shape)
    if mode == "threshold":
        return threshold_lung_seed(image)
    if mode == "gt_erode":
        return gt_eroded_seed(gt_mask)
    if mode == "gt_bbox":
        return bbox_seed(gt_mask)
    raise ValueError(f"Unknown init mode: {mode}")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    (output_dir / "masks").mkdir(parents=True, exist_ok=True)
    (output_dir / "overlays").mkdir(parents=True, exist_ok=True)

    config = DRLSEConfig(
        iterations=args.iterations,
        timestep=args.timestep,
        mu=args.mu,
        lambda_=args.lambda_weight,
        alpha=args.alpha,
        epsilon=args.epsilon,
        sigma=args.sigma,
        c0=args.c0,
        edge_weight=args.edge_weight,
        use_clahe=not args.no_clahe,
    )

    samples = list_samples(args.data_root)
    if args.max_images is not None:
        samples = samples[: args.max_images]
    if not samples:
        raise RuntimeError(f"No matched Montgomery samples found under {args.data_root}")

    rows = []
    for index, sample in enumerate(samples, start=1):
        image, gt_mask = load_sample(sample, max_side=args.max_side)
        init_mask = make_init_mask(args.init_mode, image, gt_mask)
        pred_mask, _, _ = segment_lung(
            image,
            init_mask=init_mask,
            config=config,
            postprocess=not args.no_postprocess,
        )

        row = {
            "case": sample.image_path.name,
            "dice": dice_score(pred_mask, gt_mask),
            "iou": iou_score(pred_mask, gt_mask),
            "precision": precision_score(pred_mask, gt_mask),
            "recall": recall_score(pred_mask, gt_mask),
            "pred_pixels": int(pred_mask.sum()),
            "gt_pixels": int(gt_mask.sum()),
            "height": int(image.shape[0]),
            "width": int(image.shape[1]),
        }
        rows.append(row)

        save_mask(pred_mask, output_dir / "masks" / f"{sample.name}_pred.png")
        save_overlay(
            image,
            pred_mask=pred_mask,
            gt_mask=gt_mask,
            init_mask=init_mask,
            path=output_dir / "overlays" / f"{sample.name}_overlay.png",
        )
        print(
            f"[{index:03d}/{len(samples):03d}] {sample.image_path.name} "
            f"dice={row['dice']:.4f} iou={row['iou']:.4f}"
        )

    metrics = pd.DataFrame(rows)
    metrics.to_csv(output_dir / "metrics.csv", index=False, encoding="utf-8-sig")

    summary = {
        "data_root": str(Path(args.data_root)),
        "num_cases": len(rows),
        "init_mode": args.init_mode,
        "max_side": args.max_side,
        "config": asdict(config),
        "mean_metrics": {
            "dice": float(metrics["dice"].mean()),
            "iou": float(metrics["iou"].mean()),
            "precision": float(metrics["precision"].mean()),
            "recall": float(metrics["recall"].mean()),
        },
    }
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nSummary")
    print(json.dumps(summary["mean_metrics"], indent=2))
    print(f"Saved results to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
