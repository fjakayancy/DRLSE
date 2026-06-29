from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


Array = np.ndarray


def save_mask(mask: Array, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(path, mask.astype(np.uint8) * 255, cmap="gray", vmin=0, vmax=255)


def save_overlay(
    image: Array,
    pred_mask: Array,
    gt_mask: Array,
    init_mask: Array,
    path: str | Path,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(image, cmap="gray")
    if init_mask.any():
        ax.contour(init_mask.astype(float), levels=[0.5], colors="dodgerblue", linewidths=1.0)
    if gt_mask.any():
        ax.contour(gt_mask.astype(float), levels=[0.5], colors="lime", linewidths=1.1)
    if pred_mask.any():
        ax.contour(pred_mask.astype(float), levels=[0.5], colors="red", linewidths=1.1)
    ax.set_axis_off()
    ax.set_title("blue=init, red=DRLSE, green=manual", fontsize=10)
    fig.tight_layout(pad=0)
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
