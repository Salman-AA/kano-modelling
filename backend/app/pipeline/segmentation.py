"""Garment segmentation, detail-zone extraction, and ControlNet conditioning maps.

Engine priority:
1. Existing clean alpha channel (transparent PNG/WEBP uploads).
2. Optional `rembg` neural segmentation when installed on capable hardware.
3. Enhanced deterministic multi-cluster perceptual-Lab segmenter (pure NumPy/Pillow):
   - Safe on low-memory CPUs (no PyTorch / GPU required).
   - Quantizes border strips into multiple background color clusters so **multi-color
     patterned backdrops** (carpets, tiled floors, wooden tables, beds) are modelled
     accurately instead of collapsing to one global median color.
   - Works in approximate CIELAB perceptual color space (greatly improves separation
     of dark/muted garments like olive-green from warm red/cream/beige backgrounds).
   - Combines border-seeded flood-fill with global background-cluster suppression to
     remove trapped interior background islands (e.g. carpet rectangles next to sleeves).
   - Selects the dominant garment connected component (removing corner clutter/feet),
     fills interior garment holes (preserving dark zippers, seams, and buttons), and
     refines outer contours WITHOUT aggressively eroding sleeve-edge embroidery/trims.
   - Emits clean background-free Sobel edge maps (boosting internal trims/stitching),
     accurate core-interior dominant color swatches, detail zoom crops (hood/neckline +
     sleeve cuffs) for downstream AI inspection, and background-leak diagnostics.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageFilter

from ..models import ColorSwatch


@dataclass
class SegmentationResult:
    garment_rgba: Image.Image  # Tight-cropped RGBA with transparent background
    mask_image: Image.Image  # Grayscale 'L' alpha mask (cropped)
    full_mask_image: Image.Image  # Grayscale 'L' alpha mask (full input size)
    edge_map_image: Image.Image  # ControlNet-style structural edge map (RGB)
    bbox: tuple[int, int, int, int]  # (left, top, right, bottom)
    coverage: float  # Fraction of original frame occupied by garment
    dominant_colors: list[ColorSwatch]
    engine: str
    warnings: list[str]
    background_leak_ratio: float = 0.0
    background_complexity: float = 0.0
    detail_crops: dict[str, Image.Image] = field(default_factory=dict)
    condition_notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Color space conversion (sRGB -> approximate CIELAB, pure NumPy)
# ---------------------------------------------------------------------------

def _rgb_to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB (..., 3) array to float32 CIELAB (D65)."""
    rgb = rgb_u8.astype(np.float32) / 255.0
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)

    x = linear[..., 0] * 0.4124564 + linear[..., 1] * 0.3575761 + linear[..., 2] * 0.1804375
    y = linear[..., 0] * 0.2126729 + linear[..., 1] * 0.7151522 + linear[..., 2] * 0.0721750
    z = linear[..., 0] * 0.0193339 + linear[..., 1] * 0.1191920 + linear[..., 2] * 0.9503041

    # D65 white point normalization
    x /= 0.95047
    z /= 1.08883

    delta = 6.0 / 29.0
    d3 = delta ** 3
    coef = 1.0 / (3.0 * delta * delta)

    def f(t: np.ndarray) -> np.ndarray:
        return np.where(t > d3, np.cbrt(np.maximum(t, 0.0)), coef * t + 4.0 / 29.0)

    fx, fy, fz = f(x), f(y), f(z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.stack([L, a, b], axis=-1).astype(np.float32)


def _extract_border_bg_clusters(
    rgb_arr: np.ndarray,
    lab_arr: np.ndarray,
    k: int = 8,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Quantize border strips into up to `k` representative CIELAB background clusters.

    Returns `(cluster_centers_lab, cluster_weights, background_complexity_std)`.
    """
    h, w, _ = rgb_arr.shape
    strip = max(3, min(14, min(h, w) // 18))
    border_rgb = np.concatenate(
        [
            rgb_arr[:strip, :, :].reshape(-1, 3),
            rgb_arr[-strip:, :, :].reshape(-1, 3),
            rgb_arr[:, :strip, :].reshape(-1, 3),
            rgb_arr[:, -strip:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    border_lab = np.concatenate(
        [
            lab_arr[:strip, :, :].reshape(-1, 3),
            lab_arr[-strip:, :, :].reshape(-1, 3),
            lab_arr[:, :strip, :].reshape(-1, 3),
            lab_arr[:, -strip:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_complexity = float(np.mean(np.std(border_lab, axis=0)))

    # Fast deterministic clustering using Pillow MEDIANCUT on border RGB pixels.
    step = max(1, len(border_rgb) // 4000)
    sample_rgb = border_rgb[::step]
    sample_img = Image.fromarray(sample_rgb.reshape(-1, 1, 3).astype(np.uint8), mode="RGB")
    quant = sample_img.quantize(colors=k, method=Image.Quantize.MEDIANCUT)
    palette = quant.getpalette() or []
    counts = quant.getcolors() or []
    total = float(sum(c for c, _ in counts) or 1)

    centers_rgb: list[list[int]] = []
    weights: list[float] = []
    for count, idx in sorted(counts, key=lambda x: x[0], reverse=True):
        frac = float(count) / total
        if frac < 0.025:
            continue
        base = idx * 3
        if base + 2 < len(palette):
            centers_rgb.append([palette[base], palette[base + 1], palette[base + 2]])
            weights.append(frac)

    if not centers_rgb:
        med_rgb = np.median(border_rgb, axis=0).astype(np.uint8)
        centers_rgb = [[int(med_rgb[0]), int(med_rgb[1]), int(med_rgb[2])]]
        weights = [1.0]

    centers_lab = _rgb_to_lab(np.array(centers_rgb, dtype=np.uint8))
    return centers_lab, np.array(weights, dtype=np.float32), bg_complexity


def _min_lab_distance_to_clusters(
    lab_arr: np.ndarray,
    centers_lab: np.ndarray,
    chroma_weight: float = 1.15,
) -> np.ndarray:
    """Compute perceptual ΔE distance from every pixel to its nearest background cluster.

    Slightly upweights a*/b* chroma relative to L* so shadows on the background
    (darker red carpet, shadowed cream tile) still match the background cluster while
    differently-hued garments (e.g. olive green) stand out sharply.
    """
    h, w, _ = lab_arr.shape
    flat = lab_arr.reshape(-1, 3)
    best = np.full(flat.shape[0], 1e9, dtype=np.float32)
    scale = np.array([0.85, chroma_weight, chroma_weight], dtype=np.float32)
    for c in centers_lab:
        diff = (flat - c) * scale
        dist = np.sqrt(np.sum(diff * diff, axis=1))
        np.minimum(best, dist, out=best)
    return best.reshape(h, w)


# ---------------------------------------------------------------------------
# Connected component & hole-filling helpers (pure NumPy)
# ---------------------------------------------------------------------------

def _label_components(binary: np.ndarray) -> tuple[np.ndarray, int, list[int]]:
    """4-connected component labeling on a boolean/uint8 mask (fast BFS on <= 320px grid)."""
    h, w = binary.shape
    labels = np.zeros((h, w), dtype=np.int32)
    sizes: list[int] = [0]
    current = 0

    ys, xs = np.nonzero(binary)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if labels[sy, sx] != 0:
            continue
        current += 1
        q: deque[tuple[int, int]] = deque([(sy, sx)])
        labels[sy, sx] = current
        count = 1
        while q:
            cy, cx = q.popleft()
            if cy > 0 and binary[cy - 1, cx] and labels[cy - 1, cx] == 0:
                labels[cy - 1, cx] = current
                q.append((cy - 1, cx))
                count += 1
            if cy + 1 < h and binary[cy + 1, cx] and labels[cy + 1, cx] == 0:
                labels[cy + 1, cx] = current
                q.append((cy + 1, cx))
                count += 1
            if cx > 0 and binary[cy, cx - 1] and labels[cy, cx - 1] == 0:
                labels[cy, cx - 1] = current
                q.append((cy, cx - 1))
                count += 1
            if cx + 1 < w and binary[cy, cx + 1] and labels[cy, cx + 1] == 0:
                labels[cy, cx + 1] = current
                q.append((cy, cx + 1))
                count += 1
        sizes.append(count)
    return labels, current, sizes


def _select_garment_components(
    fg_bool: np.ndarray,
    bg_dist: np.ndarray,
) -> np.ndarray:
    """Keep the primary garment component (center-weighted) and drop stray clutter."""
    h, w = fg_bool.shape
    labels, num, sizes = _label_components(fg_bool)
    if num == 0:
        return fg_bool

    yy, xx = np.mgrid[0:h, 0:w]
    cy_img, cx_img = h * 0.48, w * 0.50
    max_rad = np.hypot(cx_img, cy_img) or 1.0

    best_score = -1.0
    best_label = 1
    comp_stats: list[tuple[int, int, float, float, float]] = []

    for lbl in range(1, num + 1):
        sz = sizes[lbl]
        if sz < 20:
            continue
        m = labels == lbl
        mean_y = float(np.mean(yy[m]))
        mean_x = float(np.mean(xx[m]))
        # Penalize tiny corner fragments touching outer border (e.g. a foot/shoe at bottom-left).
        dist_center = float(np.hypot(mean_x - cx_img, mean_y - cy_img)) / max_rad
        center_bonus = max(0.15, 1.0 - dist_center * 0.95)
        edge_touch = (
            np.mean(m[0, :]) + np.mean(m[-1, :]) + np.mean(m[:, 0]) + np.mean(m[:, -1])
        )
        border_penalty = max(0.25, 1.0 - float(edge_touch) * 2.2)
        distinctness = float(np.clip(np.median(bg_dist[m]) / 24.0, 0.4, 2.2))
        score = float(sz) * center_bonus * border_penalty * distinctness
        comp_stats.append((lbl, sz, score, dist_center, distinctness))
        if score > best_score:
            best_score = score
            best_label = lbl

    if not comp_stats:
        return fg_bool

    primary_sz = sizes[best_label]
    keep = labels == best_label
    # Optionally retain large clearly-garment detached pieces (e.g. matching belt/cuff)
    # only if near center and strongly distinct from the background.
    for lbl, sz, _score, dist_center, distinctness in comp_stats:
        if lbl == best_label:
            continue
        if sz >= max(120, int(primary_sz * 0.14)) and dist_center < 0.55 and distinctness > 1.25:
            keep |= labels == lbl
    return keep


def _fill_interior_holes(fg_bool: np.ndarray) -> np.ndarray:
    """Fill holes completely enclosed inside the garment mask (e.g. zippers/buttons)."""
    h, w = fg_bool.shape
    exterior = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()

    def seed(y: int, x: int) -> None:
        if not fg_bool[y, x] and not exterior[y, x]:
            exterior[y, x] = True
            q.append((y, x))

    for x in range(w):
        seed(0, x)
        seed(h - 1, x)
    for y in range(h):
        seed(y, 0)
        seed(y, w - 1)

    while q:
        cy, cx = q.popleft()
        if cy > 0 and not fg_bool[cy - 1, cx] and not exterior[cy - 1, cx]:
            exterior[cy - 1, cx] = True
            q.append((cy - 1, cx))
        if cy + 1 < h and not fg_bool[cy + 1, cx] and not exterior[cy + 1, cx]:
            exterior[cy + 1, cx] = True
            q.append((cy + 1, cx))
        if cx > 0 and not fg_bool[cy, cx - 1] and not exterior[cy, cx - 1]:
            exterior[cy, cx - 1] = True
            q.append((cy, cx - 1))
        if cx + 1 < w and not fg_bool[cy, cx + 1] and not exterior[cy, cx + 1]:
            exterior[cy, cx + 1] = True
            q.append((cy, cx + 1))

    return ~exterior


# ---------------------------------------------------------------------------
# Color swatches, ControlNet edge map & detail crops
# ---------------------------------------------------------------------------

def _extract_dominant_colors(rgba: Image.Image, k: int = 5) -> list[ColorSwatch]:
    """Quantize strictly interior garment pixels so background fringes never skew swatches."""
    arr = np.asarray(rgba.convert("RGBA"))
    alpha_img = Image.fromarray(arr[:, :, 3], mode="L")
    # Erode 3px only for swatch sampling (never modifies the actual mask/image!).
    eroded = np.asarray(alpha_img.filter(ImageFilter.MinFilter(size=5)), dtype=np.uint8)
    mask = eroded > 220
    if int(np.sum(mask)) < 80:
        mask = arr[:, :, 3] > 200
    fg_pixels = arr[mask][:, :3]
    if fg_pixels.size == 0:
        return []

    step = max(1, len(fg_pixels) // 6000)
    sample = fg_pixels[::step]
    sample_img = Image.fromarray(sample.reshape(-1, 1, 3).astype(np.uint8), mode="RGB")
    quant = sample_img.quantize(colors=k, method=Image.Quantize.MEDIANCUT)
    palette = quant.getpalette() or []
    counts = quant.getcolors() or []
    total = sum(c for c, _ in counts) or 1

    swatches: list[ColorSwatch] = []
    for count, idx in sorted(counts, key=lambda x: x[0], reverse=True)[:k]:
        base = idx * 3
        if base + 2 >= len(palette):
            continue
        r, g, b = int(palette[base]), int(palette[base + 1]), int(palette[base + 2])
        coverage = round(float(count) / float(total), 3)
        if coverage < 0.03:
            continue
        swatches.append(
            ColorSwatch(
                hex=f"#{r:02X}{g:02X}{b:02X}",
                rgb=[r, g, b],
                coverage=coverage,
            )
        )
    return swatches


def _compute_sobel_edges(gray_arr: np.ndarray, mask_arr: np.ndarray) -> Image.Image:
    """Compute a clean background-free ControlNet-style structural edge map.

    Preserves garment contour, neckline/hood, zippers, pleats, seams, and delicate
    sleeve-edge embroidery while completely suppressing external backdrop clutter.
    """
    g = gray_arr.astype(np.float32)
    padded = np.pad(g, 1, mode="edge")
    gx = (
        -padded[:-2, :-2] + padded[:-2, 2:]
        - 2.0 * padded[1:-1, :-2] + 2.0 * padded[1:-1, 2:]
        - padded[2:, :-2] + padded[2:, 2:]
    )
    gy = (
        -padded[:-2, :-2] - 2.0 * padded[:-2, 1:-1] - padded[:-2, 2:]
        + padded[2:, :-2] + 2.0 * padded[2:, 1:-1] + padded[2:, 2:]
    )
    mag = np.hypot(gx, gy)

    fg_bool = mask_arr > 80
    # Normalize strictly against INSIDE-garment gradients so high-contrast background
    # patterns never squash subtle stitching, zippers, or embroidery!
    if np.any(fg_bool):
        fg_mag = mag[fg_bool]
        peak = float(np.percentile(fg_mag, 97.5)) or 1.0
    else:
        peak = float(np.percentile(mag, 98)) or 1.0

    norm = np.clip((mag / peak) * 255.0, 0, 255)
    # Zero out background completely — prevents carpet/tile edge contamination.
    inside = np.where(fg_bool, norm, 0.0)
    # Slightly lower threshold inside the garment to keep fine embroidery & stitching lines.
    edge_u8 = np.where(inside > 28.0, np.clip(inside * 1.25, 0, 255), 0).astype(np.uint8)

    # Render crisp gold-on-obsidian control visualization for inspector & conditioning.
    rgb = np.zeros((edge_u8.shape[0], edge_u8.shape[1], 3), dtype=np.uint8)
    rgb[:, :, 0] = np.clip(edge_u8 * 0.96, 0, 255).astype(np.uint8)
    rgb[:, :, 1] = np.clip(edge_u8 * 0.88, 0, 255).astype(np.uint8)
    rgb[:, :, 2] = np.clip(edge_u8 * 0.72, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def _extract_detail_crops(garment_rgba: Image.Image) -> dict[str, Image.Image]:
    """Extract high-resolution detail crops of hood/collar, sleeve cuffs, and center closure.

    Live AI virtual try-on / multimodal image generators receive these crops alongside
    the full garment so small decorative details (e.g. sleeve-edge embroidery, zippers,
    buttons, neckline trim) are never smoothed away during whole-image resizing.
    """
    arr = np.asarray(garment_rgba.convert("RGBA"))
    h, w, _ = arr.shape
    mask = arr[:, :, 3] > 120
    crops: dict[str, Image.Image] = {}

    def _safe_crop(x1: int, y1: int, x2: int, y2: int) -> Image.Image | None:
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 < 24 or y2 - y1 < 24:
            return None
        return garment_rgba.crop((x1, y1, x2, y2))

    # 1. Hood / Neckline / Upper Closure (top 32%, center 46%)
    upper = _safe_crop(int(w * 0.27), 0, int(w * 0.73), int(h * 0.32))
    if upper is not None:
        crops["neckline_hood"] = upper

    # 2. Detect left & right sleeve extremes within upper half (where horizontal span peaks)
    upper_end = max(20, int(h * 0.48))
    upper_mask = mask[:upper_end, :]
    ys, xs = np.nonzero(upper_mask)
    if len(xs) > 40:
        min_x, max_x = int(np.min(xs)), int(np.max(xs))
        span = max_x - min_x
        if span > int(w * 0.65):
            # Leftmost sleeve-edge cuff patch
            l_pts_y = ys[xs < min_x + max(12, int(span * 0.14))]
            if len(l_pts_y) > 0:
                lcy = int(np.median(l_pts_y))
                pad = max(24, int(min(w, h) * 0.09))
                lc = _safe_crop(min_x - 6, lcy - pad, min_x + int(pad * 1.9), lcy + pad)
                if lc is not None:
                    crops["left_sleeve_cuff"] = lc
            # Rightmost sleeve-edge cuff patch
            r_pts_y = ys[xs > max_x - max(12, int(span * 0.14))]
            if len(r_pts_y) > 0:
                rcy = int(np.median(r_pts_y))
                pad = max(24, int(min(w, h) * 0.09))
                rc = _safe_crop(max_x - int(pad * 1.9), rcy - pad, max_x + 6, rcy + pad)
                if rc is not None:
                    crops["right_sleeve_cuff"] = rc

    # 3. Hemline / Bottom border crop (bottom 22%)
    hem = _safe_crop(int(w * 0.12), int(h * 0.78), int(w * 0.88), h)
    if hem is not None:
        crops["hem_border"] = hem

    return crops


def _analyze_condition_notes(
    garment_rgba: Image.Image,
    bg_complexity: float,
    coverage: float,
    has_sleeve_crops: bool,
) -> list[str]:
    """Emit structured, honest observations about input photo condition & wrinkle likelihood."""
    notes: list[str] = []
    arr = np.asarray(garment_rgba.convert("RGBA"))
    mask = arr[:, :, 3] > 180
    gw, gh = garment_rgba.size
    aspect = float(gw) / float(max(gh, 1))

    if (aspect > 0.84 and has_sleeve_crops) or has_sleeve_crops:
        notes.append(
            "Flat-lay / outstretched sleeve capture detected — natural shoulder drop and "
            "hanging drape should be reconstructed during model generation."
        )
    if bg_complexity > 12.0:
        notes.append(
            "Patterned or textured background detected — multi-cluster perceptual Lab segmentation "
            "was applied to remove background contamination."
        )
    # Estimate soft internal shading variance (proxy for creases/folds vs flat cloth).
    if int(np.sum(mask)) > 100:
        gray = np.asarray(garment_rgba.convert("L"), dtype=np.float32)
        p = np.pad(gray, 1, mode="edge")
        gx = p[1:-1, 2:] - p[1:-1, :-2]
        gy = p[2:, 1:-1] - p[:-2, 1:-1]
        grad = np.hypot(gx, gy)[mask]
        mid_grad_ratio = float(np.mean((grad > 6.0) & (grad < 28.0)))
        if mid_grad_ratio > 0.22:
            notes.append(
                "Possible surface creases/folds detected — AI prompt instructs smoothing accidental "
                "wrinkles while keeping intentional pleats, seams, zippers, and embroidery intact."
            )
    if coverage < 0.14:
        notes.append(
            "Garment occupies a small portion of the frame — closer framing improves embroidery "
            "and texture preservation."
        )
    return notes


# ---------------------------------------------------------------------------
# Segmenters
# ---------------------------------------------------------------------------

def _try_rembg_segment(image: Image.Image) -> Image.Image | None:
    """Use optional `rembg` neural segmentation if installed in the environment."""
    try:
        from rembg import remove  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        out = remove(image.convert("RGBA"))
        return out.convert("RGBA") if isinstance(out, Image.Image) else None
    except Exception:
        return None


def _has_useful_alpha(image: Image.Image) -> bool:
    """Detect if the uploaded PNG/WEBP already has a clean transparent cutout."""
    if "A" not in image.getbands():
        return False
    alpha = np.asarray(image.getchannel("A"))
    transparent_ratio = float(np.mean(alpha < 25))
    opaque_ratio = float(np.mean(alpha > 230))
    return transparent_ratio > 0.08 and opaque_ratio > 0.08


def _multicluster_lab_segment(
    rgb_img: Image.Image,
) -> tuple[np.ndarray, float, float, list[str]]:
    """Multi-cluster CIELAB garment segmenter robust to patterned carpets, beds, and floors.

    Algorithm:
    1. Downscale to <= 320px working grid and convert to perceptual CIELAB.
    2. Quantize all 4 border strips into up to 8 representative background clusters.
    3. Compute each pixel's minimum weighted ΔE distance to the border clusters.
    4. Run adaptive border-seeded flood-fill + global background-cluster suppression
       (removes trapped patterned carpet/tile islands inside sleeve/hem pockets!).
    5. Select the dominant center-weighted connected component (drops corners, shoes, specks).
    6. Fill enclosed interior holes so dark zippers, seams, and buttons remain solid.
    7. Upsample mask cleanly to full original resolution with gentle edge smoothing
       (NO aggressive double-erosion so delicate sleeve-edge embroidery stays intact!).
    """
    warnings: list[str] = []
    orig_w, orig_h = rgb_img.size
    scale = min(1.0, 320.0 / float(max(orig_w, orig_h)))
    work_w = max(32, int(round(orig_w * scale)))
    work_h = max(32, int(round(orig_h * scale)))

    small = rgb_img.resize((work_w, work_h), Image.Resampling.BILINEAR)
    rgb_small = np.asarray(small, dtype=np.uint8)
    lab_small = _rgb_to_lab(rgb_small)

    centers_lab, _weights, bg_complexity = _extract_border_bg_clusters(rgb_small, lab_small, k=8)
    bg_dist = _min_lab_distance_to_clusters(lab_small, centers_lab, chroma_weight=1.18)

    # Also compute distance strictly to the 2 most dominant border colors for studio safety.
    primary_dist = _min_lab_distance_to_clusters(
        lab_small, centers_lab[: min(2, len(centers_lab))], chroma_weight=1.0
    )

    # Adaptive perceptual ΔE threshold based on border complexity.
    if bg_complexity < 8.0:
        # Clean plain studio wall / white backdrop
        seed_thresh = 10.5
        interior_bg_thresh = 8.0
        nbr_thresh = 7.5
    elif bg_complexity < 20.0:
        # Mild gradient or textured wall
        seed_thresh = 14.0
        interior_bg_thresh = 11.0
        nbr_thresh = 9.0
    else:
        # Multi-color / patterned carpet, floor tile, or bedsheet
        seed_thresh = 18.0
        interior_bg_thresh = 16.5
        nbr_thresh = 11.0
        warnings.append(
            "Busy or patterned background detected. Multi-cluster perceptual segmentation was used "
            "to isolate the garment; verify edges in the inspector before publishing."
        )

    # Step A: Border-seeded flood-fill against all background clusters.
    visited = np.zeros((work_h, work_w), dtype=bool)
    is_bg = np.zeros((work_h, work_w), dtype=bool)
    q: deque[tuple[int, int]] = deque()

    def try_seed(y: int, x: int) -> None:
        if not visited[y, x] and bg_dist[y, x] <= seed_thresh:
            visited[y, x] = True
            is_bg[y, x] = True
            q.append((y, x))

    for x in range(work_w):
        try_seed(0, x)
        try_seed(work_h - 1, x)
    for y in range(work_h):
        try_seed(y, 0)
        try_seed(y, work_w - 1)

    while q:
        cy, cx = q.popleft()
        c_lab = lab_small[cy, cx]
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < work_h and 0 <= nx < work_w and not visited[ny, nx]:
                d_bg = bg_dist[ny, nx]
                if d_bg <= seed_thresh * 0.85:
                    visited[ny, nx] = True
                    is_bg[ny, nx] = True
                    q.append((ny, nx))
                elif d_bg <= seed_thresh * 1.45:
                    d_nbr = float(np.linalg.norm(lab_small[ny, nx] - c_lab))
                    if d_nbr <= nbr_thresh:
                        visited[ny, nx] = True
                        is_bg[ny, nx] = True
                        q.append((ny, nx))

    # Step B: Suppress trapped background islands matching border clusters (e.g. red/cream
    # carpet squares inside sleeve corners on patterned rugs!).
    # Only suppress pixels that closely match border background clusters.
    if bg_complexity >= 10.0:
        is_bg |= bg_dist <= interior_bg_thresh
    else:
        is_bg |= primary_dist <= interior_bg_thresh * 0.72

    fg = ~is_bg

    # Mild morphological cleanup at working res (median removes single-pixel specks
    # without eating thin sleeves or delicate cuffs).
    fg_img = Image.fromarray((fg.astype(np.uint8) * 255), mode="L")
    fg_img = fg_img.filter(ImageFilter.MedianFilter(size=3))
    fg_clean = np.asarray(fg_img, dtype=np.uint8) > 128

    # Step C: Keep the main center-weighted garment component (drops corner clutter/feet).
    fg_main = _select_garment_components(fg_clean, bg_dist)

    # Step D: Fill interior holes so dark zippers, seams, and embroidered highlights stay intact.
    fg_filled = _fill_interior_holes(fg_main)

    # Step C: Suppress small chromatic fringe blobs clinging to the garment silhouette.
    # For a garment whose dominant interior color is distinct from a red/beige border,
    # pixels near the outer boundary whose CIELAB chroma matches a border cluster much
    # better than the garment core are stripped cleanly.
    if np.any(fg_filled):
        core_img = Image.fromarray((fg_filled.astype(np.uint8) * 255), mode="L").filter(
            ImageFilter.MinFilter(size=5)
        )
        core_bool = np.asarray(core_img, dtype=np.uint8) > 128
        if int(np.sum(core_bool)) > 80:
            fg_med_lab = np.median(lab_small[core_bool], axis=0)
            fg_dist_small = np.linalg.norm(
                (lab_small - fg_med_lab) * np.array([0.55, 1.35, 1.35], dtype=np.float32),
                axis=2,
            )
            # Only inspect a narrow outer band (outer 9px at working resolution) so dark
            # zippers, embroidery, and trims inside the garment core are NEVER touched!
            eroded_band = np.asarray(
                Image.fromarray((fg_filled.astype(np.uint8) * 255), mode="L").filter(
                    ImageFilter.MinFilter(size=11)
                ),
                dtype=np.uint8,
            ) > 128
            outer_band = fg_filled & (~eroded_band)
            # Remove outer-band pixels that are much closer to a border background cluster
            # than to the garment's own median color AND clearly distinct from garment core.
            stuck_bg = outer_band & (bg_dist < fg_dist_small * 0.82) & (fg_dist_small > 16.0)
            fg_filled = fg_filled & (~stuck_bg)
            # Re-clean isolated specks and keep main component after trimming clinging motif.
            fg_trim = Image.fromarray((fg_filled.astype(np.uint8) * 255), mode="L").filter(
                ImageFilter.MedianFilter(size=3)
            )
            fg_filled = _fill_interior_holes(
                _select_garment_components(np.asarray(fg_trim, dtype=np.uint8) > 128, bg_dist)
            )

    # Check if any residual pixels inside the kept mask still look strongly like border bg.
    if np.any(fg_filled):
        leak_ratio = float(np.mean(bg_dist[fg_filled] <= seed_thresh * 0.70))
    else:
        leak_ratio = 1.0

    # Step E: Upsample mask smoothly to full original resolution and run fast boundary-band
    # anti-aliasing so sleeve cuffs, hood edges, and borders stay smooth without jaggies.
    mask_small_img = Image.fromarray((fg_filled.astype(np.uint8) * 255), mode="L")
    mask_full = mask_small_img.resize((orig_w, orig_h), Image.Resampling.BICUBIC)
    blur_r = max(1.1, min(2.2, float(max(orig_w, orig_h)) / 520.0))
    mask_full = mask_full.filter(ImageFilter.GaussianBlur(radius=blur_r))
    mask_arr = np.asarray(mask_full, dtype=np.uint8).copy()

    # Gentle full-res edge cleanup: trim bright/reddish 1-2px background halo strictly in the
    # transition ring (alpha between 1 and 254 or right outside core) without eroding trims.
    full_rgb_arr = np.asarray(rgb_img, dtype=np.uint8)
    edge_ring = (mask_arr > 8) & (mask_arr < 248)
    if np.any(edge_ring) and np.any(fg_filled):
        core_small = np.asarray(
            Image.fromarray((fg_filled.astype(np.uint8) * 255), mode="L").filter(
                ImageFilter.MinFilter(size=5)
            ),
            dtype=np.uint8,
        ) > 128
        fg_med_lab_full = np.median(lab_small[core_small], axis=0) if np.any(core_small) else None
        if fg_med_lab_full is not None:
            ring_rgb = full_rgb_arr[edge_ring]
            ring_lab = _rgb_to_lab(ring_rgb)
            # Distance to border clusters vs garment core median
            ring_bg_d = np.min(
                np.stack(
                    [
                        np.sqrt(
                            np.sum(
                                ((ring_lab - c) * np.array([0.85, 1.18, 1.18], dtype=np.float32)) ** 2,
                                axis=1,
                            )
                        )
                        for c in centers_lab
                    ],
                    axis=1,
                ),
                axis=1,
            )
            ring_fg_d = np.sqrt(
                np.sum(
                    ((ring_lab - fg_med_lab_full) * np.array([0.55, 1.35, 1.35], dtype=np.float32)) ** 2,
                    axis=1,
                )
            )
            is_halo = (ring_bg_d < ring_fg_d * 0.90) & (ring_fg_d > 14.0)
            ring_vals = mask_arr[edge_ring]
            ring_vals = np.where(is_halo, 0, ring_vals).astype(np.uint8)
            mask_arr[edge_ring] = ring_vals

    # Crisp smooth alpha ramp keeping interior solid at 255 and exterior clean at 0.
    mask_arr = np.where(mask_arr > 185, 255, np.where(mask_arr < 70, 0, mask_arr)).astype(np.uint8)

    if leak_ratio > 0.14:
        warnings.append(
            f"Possible background residue detected ({leak_ratio * 100:.0f}% similarity to border colors). "
            "Check the cutout preview — if background remains, try a plain contrasting surface."
        )

    return mask_arr, round(leak_ratio, 4), round(bg_complexity, 2), warnings


def segment_garment(image: Image.Image) -> SegmentationResult:
    """Segment the garment cleanly from the input image and build conditioning maps."""
    warnings: list[str] = []
    rgba_in = image.convert("RGBA")
    rgb_in = rgba_in.convert("RGB")
    w, h = rgb_in.size
    bg_leak_ratio = 0.0
    bg_complexity = 0.0

    if _has_useful_alpha(rgba_in):
        engine = "existing_alpha_cutout"
        mask_arr = np.asarray(rgba_in.getchannel("A"), dtype=np.uint8)
    else:
        rembg_out = _try_rembg_segment(rgba_in)
        if rembg_out is not None:
            engine = "rembg_neural_u2net"
            mask_arr = np.asarray(rembg_out.getchannel("A"), dtype=np.uint8)
        else:
            engine = "multicluster_lab_segmenter"
            mask_arr, bg_leak_ratio, bg_complexity, seg_warnings = _multicluster_lab_segment(rgb_in)
            warnings.extend(seg_warnings)

    coverage = float(np.mean(mask_arr > 128))
    # Fallback safety: if segmentation wiped almost the entire garment (e.g. white dress
    # on pure white studio), preserve centered region and clearly flag low confidence.
    if coverage < 0.05:
        warnings.append(
            "Low contrast between garment and background — segmentation confidence is low. "
            "Upload on a contrasting backdrop or a transparent PNG."
        )
        fallback = np.zeros((h, w), dtype=np.uint8)
        py, px = int(h * 0.08), int(w * 0.12)
        fallback[py : h - py, px : w - px] = 255
        mask_arr = fallback
        coverage = float(np.mean(mask_arr > 128))
        bg_leak_ratio = 0.5
    elif coverage > 0.94:
        warnings.append(
            "Garment fills nearly the entire frame — background margins are tight. Leaving "
            "extra breathing room around sleeves and hem improves edge extraction."
        )

    full_mask_img = Image.fromarray(mask_arr, mode="L")
    bbox = full_mask_img.getbbox() or (0, 0, w, h)
    # Safety padding so delicate sleeve-edge embroidery / scalloped cuffs are never clipped.
    pad = max(6, int(min(w, h) * 0.02))
    left = max(0, bbox[0] - pad)
    top = max(0, bbox[1] - pad)
    right = min(w, bbox[2] + pad)
    bottom = min(h, bbox[3] + pad)
    crop_bbox = (left, top, right, bottom)

    full_rgba = np.dstack([np.asarray(rgb_in, dtype=np.uint8), mask_arr])
    garment_rgba = Image.fromarray(full_rgba, mode="RGBA").crop(crop_bbox)
    crop_mask = full_mask_img.crop(crop_bbox)

    # Extract clean background-free Sobel edge conditioning map on cropped garment.
    gray_crop = np.asarray(rgb_in.crop(crop_bbox).convert("L"), dtype=np.uint8)
    edge_map = _compute_sobel_edges(gray_crop, np.asarray(crop_mask, dtype=np.uint8))

    dominant_colors = _extract_dominant_colors(garment_rgba, k=5)
    detail_crops = _extract_detail_crops(garment_rgba)
    has_sleeve_crops = "left_sleeve_cuff" in detail_crops or "right_sleeve_cuff" in detail_crops
    condition_notes = _analyze_condition_notes(garment_rgba, bg_complexity, coverage, has_sleeve_crops)

    return SegmentationResult(
        garment_rgba=garment_rgba,
        mask_image=crop_mask,
        full_mask_image=full_mask_img,
        edge_map_image=edge_map,
        bbox=crop_bbox,
        coverage=round(coverage, 4),
        dominant_colors=dominant_colors,
        engine=engine,
        warnings=warnings,
        background_leak_ratio=bg_leak_ratio,
        background_complexity=bg_complexity,
        detail_crops=detail_crops,
        condition_notes=condition_notes,
    )
