from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage import exposure, filters, measure, morphology


Array = np.ndarray


@dataclass
class DRLSEConfig:
    iterations: int = 250
    timestep: float = 5.0
    mu: float = 0.04
    lambda_: float = 5.0
    alpha: float = -3.0
    epsilon: float = 1.5
    sigma: float = 1.5
    c0: float = 2.0
    edge_weight: float = 10.0
    use_clahe: bool = True


def normalize_image(image: Array) -> Array:
    image = np.asarray(image, dtype=np.float64)
    lo, hi = np.percentile(image, (1.0, 99.0))
    if hi <= lo:
        lo = float(image.min())
        hi = float(image.max())
    image = np.clip(image, lo, hi)
    image = (image - lo) / max(hi - lo, 1e-8)
    return image


def preprocess_image(image: Array, use_clahe: bool = True) -> Array:
    image = normalize_image(image)
    if use_clahe:
        image = exposure.equalize_adapthist(image, clip_limit=0.01)
    return image.astype(np.float64, copy=False)


def edge_indicator(image: Array, sigma: float = 1.5, edge_weight: float = 10.0) -> Array:
    smooth = ndi.gaussian_filter(image, sigma=sigma)
    gy, gx = np.gradient(smooth)
    mag2 = gx * gx + gy * gy
    scale = np.percentile(mag2, 95.0)
    if scale <= 1e-12:
        scale = float(mag2.max()) + 1e-12
    return 1.0 / (1.0 + edge_weight * mag2 / scale)


def dirac(phi: Array, epsilon: float) -> Array:
    out = np.zeros_like(phi, dtype=np.float64)
    mask = np.abs(phi) <= epsilon
    out[mask] = 0.5 / epsilon * (1.0 + np.cos(np.pi * phi[mask] / epsilon))
    return out


def neumann_bound_cond(phi: Array) -> Array:
    phi = phi.copy()
    phi[0, 0] = phi[2, 2]
    phi[0, -1] = phi[2, -3]
    phi[-1, 0] = phi[-3, 2]
    phi[-1, -1] = phi[-3, -3]
    phi[0, 1:-1] = phi[2, 1:-1]
    phi[-1, 1:-1] = phi[-3, 1:-1]
    phi[1:-1, 0] = phi[1:-1, 2]
    phi[1:-1, -1] = phi[1:-1, -3]
    return phi


def divergence(nx: Array, ny: Array) -> Array:
    _, nxx = np.gradient(nx)
    nyy, _ = np.gradient(ny)
    return nxx + nyy


def distance_regularization(phi: Array) -> Array:
    py, px = np.gradient(phi)
    s = np.sqrt(px * px + py * py)
    p_prime = np.where(s <= 1.0, np.sin(2.0 * np.pi * s) / (2.0 * np.pi), s - 1.0)
    dp = np.ones_like(s)
    nonzero = s > 1e-10
    dp[nonzero] = p_prime[nonzero] / s[nonzero]
    return divergence(dp * px, dp * py)


def anatomical_lung_seed(shape: tuple[int, int]) -> Array:
    height, width = shape
    yy, xx = np.ogrid[:height, :width]

    cy = 0.50 * height
    rx = 0.095 * width
    ry = 0.205 * height
    left = ((xx - 0.36 * width) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
    right = ((xx - 0.64 * width) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
    return left | right


def threshold_lung_seed(image: Array) -> Array:
    thresh = filters.threshold_otsu(image)
    dark_region = image < thresh
    height, width = image.shape
    body_band = np.zeros_like(dark_region, dtype=bool)
    body_band[int(0.15 * height) : int(0.88 * height), int(0.12 * width) : int(0.88 * width)] = True
    seed = dark_region & body_band
    seed = morphology.remove_small_objects(seed, min_size=max(32, seed.size // 1000))
    seed = keep_largest_components(seed, count=2)
    seed = morphology.binary_erosion(seed, morphology.disk(max(2, min(image.shape) // 80)))
    return seed


def gt_eroded_seed(mask: Array, radius: int | None = None) -> Array:
    if radius is None:
        radius = max(3, min(mask.shape) // 35)
    seed = morphology.binary_erosion(mask.astype(bool), morphology.disk(radius))
    if seed.sum() == 0:
        seed = morphology.binary_erosion(mask.astype(bool), morphology.disk(max(1, radius // 2)))
    return seed


def bbox_seed(mask: Array, shrink: float = 0.25) -> Array:
    labels = measure.label(mask.astype(bool))
    seed = np.zeros_like(mask, dtype=bool)
    for region in measure.regionprops(labels):
        y0, x0, y1, x1 = region.bbox
        dy = int((y1 - y0) * shrink)
        dx = int((x1 - x0) * shrink)
        seed[y0 + dy : y1 - dy, x0 + dx : x1 - dx] = True
    return seed


def center_ellipse_seed(shape: tuple[int, int], radius_scale: float = 0.16) -> Array:
    height, width = shape
    yy, xx = np.ogrid[:height, :width]
    radius = radius_scale * min(height, width)
    return ((xx - 0.5 * width) / radius) ** 2 + ((yy - 0.5 * height) / radius) ** 2 <= 1.0


def bbox_annotation_seed(
    shape: tuple[int, int],
    bboxes: tuple[dict[str, int | str], ...],
    original_shape: tuple[int, int],
    shrink: float = 0.30,
) -> Array:
    seed = np.zeros(shape, dtype=bool)
    if not bboxes:
        return center_ellipse_seed(shape)

    scale_y = shape[0] / max(original_shape[0], 1)
    scale_x = shape[1] / max(original_shape[1], 1)
    for box in bboxes:
        x0 = int(round(float(box["xmin"]) * scale_x))
        y0 = int(round(float(box["ymin"]) * scale_y))
        x1 = int(round(float(box["xmax"]) * scale_x))
        y1 = int(round(float(box["ymax"]) * scale_y))
        x0 = max(0, min(shape[1] - 1, x0))
        x1 = max(0, min(shape[1], x1))
        y0 = max(0, min(shape[0] - 1, y0))
        y1 = max(0, min(shape[0], y1))
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            continue
        dx = int((x1 - x0) * shrink)
        dy = int((y1 - y0) * shrink)
        sx0, sx1 = x0 + dx, x1 - dx
        sy0, sy1 = y0 + dy, y1 - dy
        if sx1 > sx0 and sy1 > sy0:
            seed[sy0:sy1, sx0:sx1] = True
    if seed.sum() == 0:
        return center_ellipse_seed(shape)
    return seed


def initialize_phi(seed_mask: Array, c0: float = 2.0) -> Array:
    phi = np.full(seed_mask.shape, c0, dtype=np.float64)
    phi[seed_mask.astype(bool)] = -c0
    return phi


def run_drlse(phi0: Array, edge: Array, config: DRLSEConfig) -> Array:
    phi = phi0.astype(np.float64, copy=True)
    gy, gx = np.gradient(edge)

    for _ in range(config.iterations):
        phi = neumann_bound_cond(phi)
        dist_reg = distance_regularization(phi)

        py, px = np.gradient(phi)
        grad_norm = np.sqrt(px * px + py * py) + 1e-10
        nx = px / grad_norm
        ny = py / grad_norm
        curvature = divergence(nx, ny)
        dirac_phi = dirac(phi, config.epsilon)

        edge_term = dirac_phi * (edge * curvature + gx * nx + gy * ny)
        area_term = dirac_phi * edge
        phi += config.timestep * (
            config.mu * dist_reg + config.lambda_ * edge_term + config.alpha * area_term
        )

    return phi


def keep_largest_components(mask: Array, count: int = 2) -> Array:
    labels = measure.label(mask.astype(bool))
    regions = sorted(measure.regionprops(labels), key=lambda r: r.area, reverse=True)
    out = np.zeros_like(mask, dtype=bool)
    for region in regions[:count]:
        out[labels == region.label] = True
    return out


def postprocess_mask(mask: Array, keep_components: int = 2) -> Array:
    mask = ndi.binary_fill_holes(mask.astype(bool))
    mask = morphology.remove_small_objects(mask, min_size=max(64, mask.size // 800))
    mask = keep_largest_components(mask, count=keep_components)
    mask = ndi.binary_fill_holes(mask)
    return mask.astype(bool)


def segment_lung(
    image: Array,
    init_mask: Array,
    config: DRLSEConfig,
    postprocess: bool = True,
    keep_components: int = 2,
) -> tuple[Array, Array, Array]:
    proc = preprocess_image(image, use_clahe=config.use_clahe)
    edge = edge_indicator(proc, sigma=config.sigma, edge_weight=config.edge_weight)
    phi0 = initialize_phi(init_mask, c0=config.c0)
    phi = run_drlse(phi0, edge, config)
    mask = phi <= 0.0
    if postprocess:
        mask = postprocess_mask(mask, keep_components=keep_components)
    return mask, phi, edge

