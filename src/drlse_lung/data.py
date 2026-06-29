from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from PIL import Image
from skimage import transform


Array = np.ndarray


@dataclass(frozen=True)
class MontgomerySample:
    image_path: Path
    left_mask_path: Path
    right_mask_path: Path

    @property
    def name(self) -> str:
        return self.image_path.stem


@dataclass(frozen=True)
class KvasirSample:
    image_path: Path
    mask_path: Path
    bboxes: tuple[dict[str, int | str], ...] = ()

    @property
    def name(self) -> str:
        return self.image_path.stem


def list_samples(data_root: str | Path) -> list[MontgomerySample]:
    root = Path(data_root)
    image_dir = root / "CXR_png"
    left_dir = root / "ManualMask" / "leftMask"
    right_dir = root / "ManualMask" / "rightMask"

    samples: list[MontgomerySample] = []
    for image_path in sorted(image_dir.glob("*.png")):
        left_path = left_dir / image_path.name
        right_path = right_dir / image_path.name
        if left_path.exists() and right_path.exists():
            samples.append(MontgomerySample(image_path, left_path, right_path))
    return samples


def list_kvasir_samples(data_root: str | Path) -> list[KvasirSample]:
    root = Path(data_root)
    image_dir = root / "images"
    mask_dir = root / "masks"
    bbox_path = root / "kavsir_bboxes.json"
    bbox_data = {}
    if bbox_path.exists():
        with open(bbox_path, "r", encoding="utf-8") as f:
            bbox_data = json.load(f)

    image_paths = []
    for pattern in ("*.jpg", "*.jpeg", "*.png"):
        image_paths.extend(image_dir.glob(pattern))

    samples: list[KvasirSample] = []
    for image_path in sorted(image_paths):
        mask_path = mask_dir / image_path.name
        if not mask_path.exists():
            continue
        item = bbox_data.get(image_path.stem, {})
        bboxes = tuple(item.get("bbox", ()))
        samples.append(KvasirSample(image_path=image_path, mask_path=mask_path, bboxes=bboxes))
    return samples


def read_gray(path: str | Path) -> Array:
    return np.asarray(Image.open(path).convert("L"))


def read_binary_mask(path: str | Path) -> Array:
    return np.asarray(Image.open(path).convert("L")) > 127


def resize_image_and_mask(image: Array, mask: Array, max_side: int | None) -> tuple[Array, Array]:
    if max_side is None or max_side <= 0:
        return image, mask.astype(bool)

    height, width = image.shape[:2]
    scale = min(float(max_side) / max(height, width), 1.0)
    if scale >= 1.0:
        return image, mask.astype(bool)

    out_shape = (max(1, int(round(height * scale))), max(1, int(round(width * scale))))
    image_shape = out_shape if image.ndim == 2 else (*out_shape, image.shape[2])
    image_resized = transform.resize(
        image,
        image_shape,
        order=1,
        mode="reflect",
        anti_aliasing=True,
        preserve_range=True,
    ).astype(np.float64)
    mask_resized = transform.resize(
        mask.astype(np.uint8),
        out_shape,
        order=0,
        mode="edge",
        anti_aliasing=False,
        preserve_range=True,
    ) > 0
    return image_resized, mask_resized


def load_sample(sample: MontgomerySample, max_side: int | None = 768) -> tuple[Array, Array]:
    image = read_gray(sample.image_path)
    mask = read_binary_mask(sample.left_mask_path) | read_binary_mask(sample.right_mask_path)
    return resize_image_and_mask(image, mask, max_side=max_side)


def load_kvasir_sample(sample: KvasirSample, max_side: int | None = 512) -> tuple[Array, Array]:
    image = read_gray(sample.image_path)
    mask = read_binary_mask(sample.mask_path)
    return resize_image_and_mask(image, mask, max_side=max_side)
