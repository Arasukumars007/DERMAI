"""
Experimental Lesion Localization Module for DermAI.

Provides multi-stage classical computer-vision candidate skin lesion localization:
- Bounded <=768px analysis canvas with EXIF orientation normalization (memory-safe)
- Perceptual CIE L*a*b* color-space decomposition (handles both pigmented and
  erythematous/pinkish lesions such as ACK/BCC/SCC)
- Vectorized tile CLAHE (Contrast Limited Adaptive Histogram Equalization) on L*
- Smooth 2D IRLS quadratic illumination-surface flattening to remove uneven shadows
- Multi-cue saliency scoring with Adaptive Otsu and progressive fallback thresholds
  (Core Multi-Otsu, shadow-invariant high-pass Otsu, and chroma-erythema Otsu)
- Morphological opening, closing, and hole-filling with smart border-artifact vs.
  border-touching lesion discrimination (strictly rejects frame vignettes/bars)
- Lightweight GrabCut-inspired Ising-MRF boundary refinement in LAB space
- Accurate coordinate mapping back to original resolution for bbox, mask, overlay, ROI

LIMITATION & DISCLAIMER:
PAD-UFES-20 does not contain ground-truth segmentation masks or bounding-box
coordinates. This heuristic method provides experimental region proposal and
visualization for clinical decision support. It is NOT a supervised deep learning
segmentation model (e.g. U-Net / YOLO) and is NOT clinically validated.
"""

import gc
from io import BytesIO
from pathlib import Path
from typing import Any, Union
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import scipy.ndimage as ndi

from .memory_utils import MAX_WORKING_IMAGE_DIM, open_bounded_rgb, release_memory


METHOD_NAME = "CLAHE-LAB Adaptive Otsu + MRF Refinement (Experimental CV)"
METHOD_VERSION = "2.0.0-experimental"
RESEARCH_DISCLAIMER = (
    "Experimental heuristic lesion localization for research visualization only. "
    "PAD-UFES-20 dataset lacks ground-truth segmentation masks; this algorithm is "
    "not clinically certified and does not provide guaranteed lesion boundaries."
)

# Filtering & memory safety parameters
MAX_WORKING_DIM = MAX_WORKING_IMAGE_DIM
MAX_ANALYSIS_DIM = 768
MIN_AREA_PERCENT = 0.15    # Minimum fraction of canvas area for a valid lesion candidate
MAX_AREA_PERCENT = 85.0    # Maximum fraction of canvas area (beyond this is full frame)
BORDER_MARGIN_PIXELS = 4   # Baseline nominal edge margin reference


def _compute_otsu_threshold(gray_arr: np.ndarray) -> int:
    """
    Computes Otsu's optimal binarization threshold via inter-class variance
    maximization for an 8-bit [0, 255] grayscale array.
    """
    hist, _ = np.histogram(gray_arr, bins=256, range=(0, 256))
    total = gray_arr.size
    current_max, threshold = 0.0, 128
    sum_total = np.dot(np.arange(256), hist)
    weight_bg, sum_bg = 0, 0

    for i in range(256):
        weight_bg += hist[i]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += i * hist[i]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        var_between = float(weight_bg) * float(weight_fg) * (mean_bg - mean_fg) ** 2
        if var_between > current_max:
            current_max = var_between
            threshold = i

    return threshold


def _otsu_float(vals: np.ndarray, nbins: int = 128) -> float:
    """Computes Otsu threshold on a continuous float32 saliency array."""
    v = vals[np.isfinite(vals)]
    if v.size == 0:
        return 0.0
    vmin, vmax = float(v.min()), float(v.max())
    if vmax - vmin < 1e-4:
        return vmin
    hist, edges = np.histogram(v, bins=nbins, range=(vmin, vmax))
    hist = hist.astype(np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    total = hist.sum()
    if total == 0:
        return vmin
    sum_all = (hist * centers).sum()
    w_bg = np.cumsum(hist)
    w_fg = total - w_bg
    sum_bg = np.cumsum(hist * centers)
    valid = (w_bg > 0) & (w_fg > 0)
    var_between = np.zeros_like(hist)
    m_bg = np.divide(sum_bg, w_bg, out=np.zeros_like(sum_bg), where=valid)
    m_fg = np.divide(sum_all - sum_bg, w_fg, out=np.zeros_like(sum_bg), where=valid)
    var_between[valid] = w_bg[valid] * w_fg[valid] * (m_bg[valid] - m_fg[valid]) ** 2
    return float(centers[int(np.argmax(var_between))])


def _rgb_to_lab(arr_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Converts sRGB uint8 array (H, W, 3) to float32 CIE (L*, a*, b*)."""
    rgb = arr_u8.astype(np.float32) * (1.0 / 255.0)
    lin = np.where(rgb > 0.04045, np.power((rgb + 0.055) / 1.055, 2.4), rgb / 12.92)
    del rgb

    r, g, b_ch = lin[..., 0], lin[..., 1], lin[..., 2]
    X = (r * 0.4124564 + g * 0.3575761 + b_ch * 0.1804375) / 0.95047
    Y = r * 0.2126729 + g * 0.7151522 + b_ch * 0.0721750
    Z = (r * 0.0193339 + g * 0.1191920 + b_ch * 0.9503041) / 1.08883
    del lin

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > 0.008856, np.cbrt(t), 7.787 * t + (16.0 / 116.0))

    fx, fy, fz = _f(X), _f(Y), _f(Z)
    del X, Y, Z

    L = (116.0 * fy - 16.0).astype(np.float32)
    a = (500.0 * (fx - fy)).astype(np.float32)
    b = (200.0 * (fy - fz)).astype(np.float32)
    return L, a, b


def _apply_clahe_l(
    L_arr: np.ndarray,
    grid: tuple[int, int] = (8, 8),
    clip_limit: float = 2.5,
    nbins: int = 128,
) -> np.ndarray:
    """
    Applies tile-based Contrast Limited Adaptive Histogram Equalization (CLAHE)
    with bilinear tile interpolation to the CIE L* channel without OpenCV.
    """
    h, w = L_arr.shape
    l_q = np.clip(np.round(L_arr * ((nbins - 1) / 100.0)), 0, nbins - 1).astype(np.int32)
    gh, gw = grid
    ys = np.linspace(0, h, gh + 1, dtype=int)
    xs = np.linspace(0, w, gw + 1, dtype=int)

    cdfs = np.zeros((gh, gw, nbins), dtype=np.float32)
    cy = np.zeros(gh, dtype=np.float32)
    cx = np.zeros(gw, dtype=np.float32)

    for r in range(gh):
        y0, y1 = ys[r], ys[r + 1]
        cy[r] = 0.5 * (y0 + y1 - 1)
        for c in range(gw):
            x0, x1 = xs[c], xs[c + 1]
            if r == 0:
                cx[c] = 0.5 * (x0 + x1 - 1)
            tile = l_q[y0:y1, x0:x1]
            hist = np.bincount(tile.ravel(), minlength=nbins).astype(np.float32)
            limit = max(1.0, clip_limit * tile.size / nbins)
            excess = np.maximum(0.0, hist - limit).sum()
            hist = np.minimum(hist, limit) + (excess / nbins)
            cdf = np.cumsum(hist)
            denom = max(1.0, float(cdf[-1] - cdf[0]))
            cdfs[r, c] = ((cdf - cdf[0]) / denom) * 100.0

    yy = np.arange(h, dtype=np.float32)
    xx = np.arange(w, dtype=np.float32)
    ry = np.interp(yy, cy, np.arange(gh, dtype=np.float32))
    rx = np.interp(xx, cx, np.arange(gw, dtype=np.float32))
    r0 = np.clip(np.floor(ry).astype(np.int32), 0, gh - 1)
    r1 = np.clip(r0 + 1, 0, gh - 1)
    wy = (ry - r0)[:, None]
    c0 = np.clip(np.floor(rx).astype(np.int32), 0, gw - 1)
    c1 = np.clip(c0 + 1, 0, gw - 1)
    wx = (rx - c0)[None, :]

    v00 = cdfs[r0[:, None], c0[None, :], l_q]
    v01 = cdfs[r0[:, None], c1[None, :], l_q]
    v10 = cdfs[r1[:, None], c0[None, :], l_q]
    v11 = cdfs[r1[:, None], c1[None, :], l_q]
    out = (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * ((1.0 - wx) * v10 + wx * v11)
    return out.astype(np.float32)


def _fit_illumination_surface(chan: np.ndarray) -> np.ndarray:
    """
    Fits a smooth 2D quadratic illumination / background skin-tone surface using
    iteratively reweighted least squares (IRLS), emphasizing outer perimeter pixels
    so uneven curved lighting is flattened without absorbing central lesions or
    outlier border vignettes.
    """
    h, w = chan.shape
    step = max(1, min(h, w) // 64)
    sub = chan[::step, ::step]
    sh, sw = sub.shape
    yy, xx = np.mgrid[0:sh, 0:sw]
    yn = (yy.astype(np.float32) / max(1, sh - 1)) * 2.0 - 1.0
    xn = (xx.astype(np.float32) / max(1, sw - 1)) * 2.0 - 1.0

    rad = np.sqrt(xn ** 2 + yn ** 2)
    w_ring = np.where(rad >= 0.55, 1.0, 0.25).astype(np.float32).reshape(-1)
    med = float(np.median(sub))
    mad = max(2.0, 1.4826 * float(np.median(np.abs(sub - med))))

    X = np.stack(
        [np.ones_like(xn), xn, yn, xn ** 2, xn * yn, yn ** 2],
        axis=-1,
    ).reshape(-1, 6)
    y = sub.reshape(-1)
    wts = w_ring * np.where(np.abs(y - med) <= 2.5 * mad, 1.0, 0.1)

    coef = np.zeros(6, dtype=np.float64)
    for _ in range(2):
        Xw = X * wts[:, None]
        coef, *_ = np.linalg.lstsq(Xw, y * wts, rcond=None)
        resid = np.abs(y - X @ coef)
        scale = max(2.0, 1.4826 * float(np.median(resid)))
        wts = w_ring * np.clip((1.5 * scale) / np.maximum(resid, 1e-3), 0.05, 1.0)

    fy = (np.arange(h, dtype=np.float32)[:, None] / max(1, h - 1)) * 2.0 - 1.0
    fx = (np.arange(w, dtype=np.float32)[None, :] / max(1, w - 1)) * 2.0 - 1.0
    surf = (
        coef[0]
        + coef[1] * fx
        + coef[2] * fy
        + coef[3] * (fx ** 2)
        + coef[4] * (fx * fy)
        + coef[5] * (fy ** 2)
    )
    return surf.astype(np.float32)


def _extract_and_score_candidates(
    raw_mask: np.ndarray,
    L: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    L_surf: np.ndarray,
    a_surf: np.ndarray,
    b_surf: np.ndarray,
    sal: np.ndarray,
    allow_mild_border: bool = True,
) -> tuple[np.ndarray, dict[str, Any]] | None:
    """
    Applies morphological noise cleanup, connected-component labeling, smart
    border-vignette vs. real border-touching lesion discrimination, and LAB
    skin-to-lesion contrast scoring.
    """
    wh, ww = raw_mask.shape
    k = max(3, int(round(min(ww, wh) * 0.009)) | 1)
    struct = np.ones((k, k), dtype=bool)
    cleaned = ndi.binary_opening(raw_mask, structure=struct)
    cleaned = ndi.binary_closing(cleaned, structure=struct)
    cleaned = ndi.binary_fill_holes(cleaned)

    labeled, num_features = ndi.label(cleaned)
    if num_features == 0:
        return None

    objs = ndi.find_objects(labeled)
    margin = max(2, min(BORDER_MARGIN_PIXELS + 2, int(round(min(ww, wh) * 0.006))))
    img_cx, img_cy = ww / 2.0, wh / 2.0
    max_diag = float(np.hypot(img_cx, img_cy))
    total_pixels = float(ww * wh)

    border_ring = np.zeros((wh, ww), dtype=bool)
    bm = max(6, min(ww, wh) // 25)
    border_ring[:bm, :] = True
    border_ring[-bm:, :] = True
    border_ring[:, :bm] = True
    border_ring[:, -bm:] = True

    candidates: list[dict[str, Any]] = []
    for cid, sl in enumerate(objs, 1):
        if sl is None:
            continue
        cm = labeled[sl] == cid
        area = int(cm.sum())
        area_pct = (area / total_pixels) * 100.0
        if area_pct < MIN_AREA_PERCENT or area_pct > MAX_AREA_PERCENT:
            continue

        y1, y2 = sl[0].start, sl[0].stop
        x1, x2 = sl[1].start, sl[1].stop
        bw, bh = x2 - x1, y2 - y1

        t_top = y1 <= margin
        t_bot = y2 >= wh - margin
        t_left = x1 <= margin
        t_right = x2 >= ww - margin
        n_sides = int(t_top) + int(t_bot) + int(t_left) + int(t_right)

        span_top = (bw / ww) if t_top else 0.0
        span_bot = (bw / ww) if t_bot else 0.0
        span_left = (bh / wh) if t_left else 0.0
        span_right = (bh / wh) if t_right else 0.0
        max_span = max(span_top, span_bot, span_left, span_right)
        corners = (
            int(t_top and t_left)
            + int(t_top and t_right)
            + int(t_bot and t_left)
            + int(t_bot and t_right)
        )

        ys_loc, xs_loc = np.nonzero(cm)
        cy = y1 + float(ys_loc.mean())
        cx = x1 + float(xs_loc.mean())
        edge_dist_norm = min(cx / ww, (ww - cx) / ww, cy / wh, (wh - cy) / wh)
        norm_center_dist = float(np.hypot(cx - img_cx, cy - img_cy) / max_diag)

        # Strict artifact rejection: vignetting, corner shadows, edge stripes
        if n_sides > 0:
            if not allow_mild_border:
                continue
            if n_sides >= 3 and (corners >= 2 or max_span >= 0.80 or area_pct > 62.0):
                continue
            if max_span >= 0.72 and (corners >= 1 or edge_dist_norm < 0.16):
                continue
            if edge_dist_norm < 0.12:
                continue
            aspect = max(bw / max(1, bh), bh / max(1, bw))
            if aspect >= 3.8 and max_span >= 0.50:
                continue

        # Adaptive local contrast check in CIE LAB space against outer skin ring + fitted surface
        pad = 16
        py1, py2 = max(0, y1 - pad), min(wh, y2 + pad)
        px1, px2 = max(0, x1 - pad), min(ww, x2 + pad)
        sub_mask = labeled[py1:py2, px1:px2] == cid
        dil_outer = ndi.binary_dilation(sub_mask, iterations=14)
        dil_inner = ndi.binary_dilation(sub_mask, iterations=3)
        ring = dil_outer & (~dil_inner)
        if ring.sum() < 20:
            ring = border_ring[py1:py2, px1:px2] & (~sub_mask)
        if ring.sum() < 10:
            continue

        in_L = float(np.median(L[py1:py2, px1:px2][sub_mask]))
        in_a = float(np.median(a[py1:py2, px1:px2][sub_mask]))
        in_b = float(np.median(b[py1:py2, px1:px2][sub_mask]))
        out_L = float(np.median(L[py1:py2, px1:px2][ring]))
        out_a = float(np.median(a[py1:py2, px1:px2][ring]))
        out_b = float(np.median(b[py1:py2, px1:px2][ring]))
        ring_de = float(np.sqrt((in_L - out_L) ** 2 + 1.5 * (in_a - out_a) ** 2 + (in_b - out_b) ** 2))

        surf_L = float(np.median(L_surf[py1:py2, px1:px2][sub_mask]))
        surf_a = float(np.median(a_surf[py1:py2, px1:px2][sub_mask]))
        surf_b = float(np.median(b_surf[py1:py2, px1:px2][sub_mask]))
        surf_de = float(np.sqrt((in_L - surf_L) ** 2 + 1.5 * (in_a - surf_a) ** 2 + (in_b - surf_b) ** 2))

        effective_de = max(ring_de, 0.90 * surf_de) if n_sides == 0 else ring_de
        if n_sides == 0 and effective_de < 4.2:
            continue
        if n_sides > 0 and effective_de < 7.5:
            continue

        mean_sal = float(sal[sl][cm].mean())
        fill_ratio = area / max(1.0, float(bw * bh))
        border_penalty = 0.45 * n_sides + 0.60 * max_span
        area_bonus = 0.40 if 0.45 <= area_pct <= 45.0 else -0.20
        score = (
            (mean_sal * 0.08)
            + (effective_de * 0.09)
            + (fill_ratio * 0.50)
            + area_bonus
            - (norm_center_dist * 1.80)
            - border_penalty
        )
        candidates.append(
            {
                "label_id": cid,
                "score": score,
                "area": area,
                "area_pct": area_pct,
                "bbox": (x1, y1, x2 - 1, y2 - 1),
                "n_sides": n_sides,
                "effective_de": effective_de,
            }
        )

    if not candidates:
        return None

    candidates.sort(key=lambda c: c["score"], reverse=True)
    best = candidates[0]
    return (labeled == best["label_id"]), best


def _refine_grabcut_mrf(
    mask: np.ndarray,
    L: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """
    Lightweight GrabCut-inspired Ising-MRF energy minimization within a padded
    ROI crop around the initial candidate mask using foreground/background LAB
    diagonal-Gaussian likelihoods and 8-neighbor spatial smoothness.
    """
    wh, ww = mask.shape
    ys, xs = np.nonzero(mask)
    if ys.size < 25:
        return mask, False

    y1 = max(0, int(ys.min()) - 24)
    y2 = min(wh, int(ys.max()) + 25)
    x1 = max(0, int(xs.min()) - 24)
    x2 = min(ww, int(xs.max()) + 25)

    m = mask[y1:y2, x1:x2].copy()
    Lc, ac, bc = L[y1:y2, x1:x2], a[y1:y2, x1:x2], b[y1:y2, x1:x2]

    core = ndi.binary_erosion(m, iterations=2)
    if core.sum() < 16:
        core = m
    sure_bg = (~ndi.binary_dilation(m, iterations=5)) & ndi.binary_dilation(m, iterations=20)
    if sure_bg.sum() < 40:
        sure_bg = ~ndi.binary_dilation(m, iterations=2)
    if sure_bg.sum() < 20:
        return mask, False

    fg_mu = (float(Lc[core].mean()), float(ac[core].mean()), float(bc[core].mean()))
    fg_var = (
        max(12.0, float(Lc[core].var())),
        max(8.0, float(ac[core].var())),
        max(8.0, float(bc[core].var())),
    )
    bg_mu = (float(Lc[sure_bg].mean()), float(ac[sure_bg].mean()), float(bc[sure_bg].mean()))
    bg_var = (
        max(12.0, float(Lc[sure_bg].var())),
        max(8.0, float(ac[sure_bg].var())),
        max(8.0, float(bc[sure_bg].var())),
    )

    ll_fg = -0.5 * (
        ((Lc - fg_mu[0]) ** 2 / fg_var[0]) + np.log(fg_var[0])
        + ((ac - fg_mu[1]) ** 2 / fg_var[1]) + np.log(fg_var[1])
        + ((bc - fg_mu[2]) ** 2 / fg_var[2]) + np.log(fg_var[2])
    )
    ll_bg = -0.5 * (
        ((Lc - bg_mu[0]) ** 2 / bg_var[0]) + np.log(bg_var[0])
        + ((ac - bg_mu[1]) ** 2 / bg_var[1]) + np.log(bg_var[1])
        + ((bc - bg_mu[2]) ** 2 / bg_var[2]) + np.log(bg_var[2])
    )
    unary = np.clip(ll_fg - ll_bg, -12.0, 12.0)

    cur = m.copy()
    for _ in range(5):
        nbr_fg = ndi.uniform_filter(cur.astype(np.float32), size=5, mode="nearest")
        energy = unary + 2.2 * (2.0 * nbr_fg - 1.0)
        cur = ((energy > 0.0) | core) & (~sure_bg)

    cur = ndi.binary_fill_holes(cur)
    lbl, num_comp = ndi.label(cur)
    if num_comp == 0:
        return mask, False

    counts = np.bincount(lbl[core].ravel())
    if counts.size <= 1:
        return mask, False
    counts[0] = 0
    keep_id = int(np.argmax(counts))
    refined_crop = lbl == keep_id

    orig_area = int(mask.sum())
    new_area = int(refined_crop.sum())
    if new_area < max(20, int(0.40 * orig_area)) or new_area > int(1.85 * orig_area):
        return mask, False

    out = np.zeros_like(mask)
    out[y1:y2, x1:x2] = refined_crop
    return out, True


def detect_lesion(
    image_input: Union[str, Path, bytes, Image.Image],
    output_dir: Union[str, Path, None] = None,
    base_filename: Union[str, None] = None,
) -> dict[str, Any]:
    """
    Performs multi-stage experimental lesion localization.

    Parameters:
    - image_input: File path, bytes, or PIL Image.
    - output_dir: Optional directory to save mask, overlay, and roi images.
    - base_filename: Optional base name prefix for saved files.

    Returns dict with keys:
    - localization_status ("success" | "failed")
    - bbox ([xmin, ymin, xmax, ymax] in original image coordinates, or None)
    - bbox_normalized ([xmin/w, ymin/h, xmax/w, ymax/h], or None)
    - mask_filename, overlay_filename, roi_filename
    - candidate_area_pixels, candidate_area_percent
    - failure_reason, localization_method, method_version, disclaimer
    """
    work_base: Image.Image | None = None
    work_img: Image.Image | None = None

    try:
        # 1. Load image once bounded to <=1600px working dim while preserving true EXIF-adjusted dims
        if isinstance(image_input, (str, Path)) and not Path(image_input).is_file():
            return _failure_result(f"Image file not found: {image_input}")
        if not isinstance(image_input, (Image.Image, str, Path, bytes, bytearray)):
            return _failure_result(f"Unsupported image_input type: {type(image_input)}")
        try:
            work_base, orig_w, orig_h, _ = open_bounded_rgb(
                image_input,
                max_dim=MAX_WORKING_DIM,
                draft_target=MAX_WORKING_DIM,
                resampling=Image.Resampling.BILINEAR,
            )
        except Exception as e:
            prefix_msg = "Failed to open image file" if isinstance(image_input, (str, Path)) else "Failed to decode image bytes"
            return _failure_result(f"{prefix_msg}: {e}")

        if orig_w < 32 or orig_h < 32:
            return _failure_result("Image resolution is too small for lesion localization.")

        # 2. Bound working analysis canvas to <=768px without holding large full-res buffers
        base_w, base_h = work_base.size
        if max(base_w, base_h) > MAX_ANALYSIS_DIM:
            scale = MAX_ANALYSIS_DIM / float(max(base_w, base_h))
            target_w = max(1, int(round(base_w * scale)))
            target_h = max(1, int(round(base_h * scale)))
            work_img = work_base.resize((target_w, target_h), Image.Resampling.BILINEAR)
            if not output_dir:
                work_base.close()
                work_base = None
        else:
            work_img = work_base if not output_dir else work_base.copy()
        work_w, work_h = work_img.size

        arr_u8 = np.asarray(work_img, dtype=np.uint8)
        if float(arr_u8.std()) < 3.5:
            return _failure_result(
                "Image lacks sufficient luminance or chromatic contrast for lesion localization."
            )

        # 3. CIE L*a*b*, CLAHE contrast enhancement, and smooth illumination flattening
        L, a, b = _rgb_to_lab(arr_u8)
        del arr_u8

        L_clahe = _apply_clahe_l(L)
        L_surf = _fit_illumination_surface(L)
        Lc_surf = _fit_illumination_surface(L_clahe)
        a_surf = _fit_illumination_surface(a)
        b_surf = _fit_illumination_surface(b)

        dark_L = np.maximum(0.0, L_surf - L)
        dark_Lc = np.maximum(0.0, Lc_surf - L_clahe)
        da_pos = np.maximum(0.0, a - a_surf)
        da_abs = np.abs(a - a_surf)
        db_abs = np.abs(b - b_surf)

        sigma = max(1.4, min(work_w, work_h) / 145.0)
        sal_primary = ndi.gaussian_filter(
            (0.45 * dark_L + 0.35 * dark_Lc + 0.95 * da_pos + 0.35 * db_abs).astype(np.float32),
            sigma=sigma,
        )
        sal_chroma = ndi.gaussian_filter(
            np.sqrt(1.90 * (da_pos ** 2) + 0.55 * (da_abs ** 2) + 0.75 * (db_abs ** 2)).astype(np.float32),
            sigma=sigma,
        )

        s_bg = max(12.0, min(work_w, work_h) * 0.11)
        L_hp = np.maximum(0.0, ndi.gaussian_filter(L_clahe, sigma=s_bg) - L_clahe)
        a_hp = np.maximum(0.0, a - ndi.gaussian_filter(a, sigma=s_bg))
        sal_hipass = ndi.gaussian_filter((0.55 * L_hp + 1.10 * a_hp).astype(np.float32), sigma=sigma)

        del dark_L, dark_Lc, Lc_surf, L_clahe, L_hp, a_hp, da_pos, da_abs, db_abs

        # Physical LAB saliency floor check so smooth gradients or flat noise fail cleanly
        if (
            float(np.percentile(sal_primary, 99.5) - np.percentile(sal_primary, 10.0)) < 3.5
            and float(np.percentile(sal_chroma, 99.5)) < 4.5
        ):
            return _failure_result(
                "No distinct lesion-to-skin contrast region detected across luminance or CIE LAB color channels."
            )

        # 4. Multi-stage segmentation with Adaptive Otsu and progressive fallbacks
        chosen = None
        method_used = METHOD_NAME
        common_args = (L, a, b, L_surf, a_surf, b_surf)

        # Pass 1: Primary CLAHE + LAB Adaptive Otsu
        t_primary = max(_otsu_float(sal_primary), 3.0)
        res = _extract_and_score_candidates(sal_primary > t_primary, *common_args, sal_primary, allow_mild_border=True)
        if res is not None:
            chosen = res
            method_used = "CLAHE + CIE LAB Adaptive Otsu"

        # Pass 2: Core Multi-Otsu (breaks lighting shadow bridges connecting lesion to border)
        if chosen is None:
            fg_vals = sal_primary[sal_primary > (t_primary * 0.75)]
            if fg_vals.size > 50:
                t_multi = max(_otsu_float(fg_vals), float(np.percentile(sal_primary, 82)))
                res = _extract_and_score_candidates(sal_primary > t_multi, *common_args, sal_primary, allow_mild_border=True)
                if res is not None:
                    chosen = res
                    method_used = "Multi-Otsu Peak Saliency"

        # Pass 3: Local high-pass shadow-invariant Otsu
        if chosen is None:
            t_hipass = max(_otsu_float(sal_hipass), float(np.percentile(sal_hipass, 78)), 3.0)
            res = _extract_and_score_candidates(sal_hipass > t_hipass, *common_args, sal_hipass, allow_mild_border=True)
            if res is not None:
                chosen = res
                method_used = "Shadow-Invariant LAB High-Pass Otsu"

        # Pass 4: Chroma erythema (a*/b*) Otsu + high-percentile fallback for faint red/pink lesions
        if chosen is None:
            t_chroma = max(_otsu_float(sal_chroma), 3.2)
            res = _extract_and_score_candidates(sal_chroma > t_chroma, *common_args, sal_chroma, allow_mild_border=True)
            if res is not None:
                chosen = res
                method_used = "CIE LAB Chroma-Erythema Otsu"
            else:
                t_chroma_peak = max(float(np.percentile(sal_chroma, 88)), 4.0)
                res = _extract_and_score_candidates(sal_chroma > t_chroma_peak, *common_args, sal_chroma, allow_mild_border=True)
                if res is not None:
                    chosen = res
                    method_used = "CIE LAB Chroma Peak Fallback"

        del sal_primary, sal_chroma, sal_hipass, L_surf, a_surf, b_surf

        if chosen is None:
            return _failure_result(
                "Lesion localization could not isolate a reliable lesion region; detected saliency regions "
                "appeared consistent with frame-edge shadows, vignetting, or diffused contrast rather than a bounded lesion."
            )

        best_mask_work, best_candidate = chosen

        # 5. Lightweight GrabCut-inspired Ising-MRF boundary refinement
        refined_mask_work, did_refine = _refine_grabcut_mrf(best_mask_work, L, a, b)
        del L, a, b
        if did_refine:
            best_mask_work = refined_mask_work
            method_used = f"{method_used} + GrabCut-MRF Refinement"

        ys_ref, xs_ref = np.nonzero(best_mask_work)
        if ys_ref.size == 0:
            return _failure_result("Candidate region collapsed during boundary refinement.")

        wxmin, wymin = int(xs_ref.min()), int(ys_ref.min())
        wxmax, wymax = int(xs_ref.max()), int(ys_ref.max())
        area_work = int(ys_ref.size)
        area_pct = (area_work / float(work_w * work_h)) * 100.0

        # 6. Exact coordinate mapping from working canvas back to original resolution
        scale_x = orig_w / float(work_w)
        scale_y = orig_h / float(work_h)

        xmin = int(round(wxmin * scale_x))
        ymin = int(round(wymin * scale_y))
        xmax = int(round(wxmax * scale_x))
        ymax = int(round(wymax * scale_y))

        pad_x = int((xmax - xmin) * 0.04)
        pad_y = int((ymax - ymin) * 0.04)
        roi_xmin = max(0, xmin - pad_x)
        roi_ymin = max(0, ymin - pad_y)
        roi_xmax = min(orig_w - 1, max(roi_xmin + 1, xmax + pad_x))
        roi_ymax = min(orig_h - 1, max(roi_ymin + 1, ymax + pad_y))

        w_pad_x = int((wxmax - wxmin) * 0.04)
        w_pad_y = int((wymax - wymin) * 0.04)
        w_roi_xmin = max(0, wxmin - w_pad_x)
        w_roi_ymin = max(0, wymin - w_pad_y)
        w_roi_xmax = min(work_w - 1, max(w_roi_xmin + 1, wxmax + w_pad_x))
        w_roi_ymax = min(work_h - 1, max(w_roi_ymin + 1, wymax + w_pad_y))

        bbox = [roi_xmin, roi_ymin, roi_xmax, roi_ymax]
        bbox_normalized = [
            round(roi_xmin / orig_w, 4),
            round(roi_ymin / orig_h, 4),
            round(roi_xmax / orig_w, 4),
            round(roi_ymax / orig_h, 4),
        ]
        candidate_area_pixels = int(round(area_work * scale_x * scale_y))

        # 7. Save Visual Artifacts at bounded canvas size (ROI cropped from original)
        mask_filename = None
        overlay_filename = None
        roi_filename = None

        if output_dir:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            prefix = base_filename or "lesion"

            mask_arr = np.zeros((work_h, work_w), dtype=np.uint8)
            mask_arr[best_mask_work] = 255
            mask_img = Image.fromarray(mask_arr, mode="L")
            del mask_arr

            tint_arr = np.zeros((work_h, work_w, 4), dtype=np.uint8)
            tint_arr[best_mask_work] = [220, 38, 38, 70]
            tint_layer = Image.fromarray(tint_arr, mode="RGBA")
            del tint_arr

            overlay_img = Image.alpha_composite(work_img.convert("RGBA"), tint_layer).convert("RGB")
            tint_layer.close()

            draw = ImageDraw.Draw(overlay_img)
            line_width = max(2, int(min(work_w, work_h) / 200))
            draw.rectangle([w_roi_xmin, w_roi_ymin, w_roi_xmax, w_roi_ymax], outline="#0284c7", width=line_width + 1)
            draw.rectangle([w_roi_xmin, w_roi_ymin, w_roi_xmax, w_roi_ymax], outline="#06b6d4", width=line_width)

            if work_base is None:
                work_base, _, _, _ = open_bounded_rgb(
                    image_input,
                    max_dim=MAX_WORKING_DIM,
                    draft_target=MAX_WORKING_DIM,
                    resampling=Image.Resampling.BILINEAR,
                )
            base_w, base_h = work_base.size
            b_scale_x = base_w / float(orig_w)
            b_scale_y = base_h / float(orig_h)
            crop_x0 = max(0, min(base_w - 2, int(round(roi_xmin * b_scale_x))))
            crop_y0 = max(0, min(base_h - 2, int(round(roi_ymin * b_scale_y))))
            crop_x1 = min(base_w - 1, max(crop_x0 + 1, int(round(roi_xmax * b_scale_x))))
            crop_y1 = min(base_h - 1, max(crop_y0 + 1, int(round(roi_ymax * b_scale_y))))
            roi_img = work_base.crop((crop_x0, crop_y0, crop_x1 + 1, crop_y1 + 1))
            work_base.close()
            work_base = None

            mask_filename = f"{prefix}_mask.png"
            overlay_filename = f"{prefix}_overlay.png"
            roi_filename = f"{prefix}_roi.jpg"

            mask_img.save(out_path / mask_filename, format="PNG", compress_level=2)
            overlay_img.save(out_path / overlay_filename, format="PNG", compress_level=2)
            roi_path = out_path / roi_filename
            roi_img.save(roi_path, format="JPEG", quality=90)
            if roi_path.stat().st_size > 10 * 1024 * 1024:
                for q in (82, 72, 62):
                    roi_img.save(roi_path, format="JPEG", quality=q)
                    if roi_path.stat().st_size <= 10 * 1024 * 1024:
                        break

            mask_img.close()
            overlay_img.close()
            roi_img.close()

        return {
            "localization_status": "success",
            "bbox": bbox,
            "bbox_normalized": bbox_normalized,
            "mask_filename": mask_filename,
            "overlay_filename": overlay_filename,
            "roi_filename": roi_filename,
            "candidate_area_pixels": candidate_area_pixels,
            "candidate_area_percent": round(area_pct, 2),
            "failure_reason": None,
            "localization_method": method_used,
            "method_version": METHOD_VERSION,
            "disclaimer": RESEARCH_DISCLAIMER,
        }
    finally:
        if work_img is not None and work_img is not work_base and work_img is not image_input:
            work_img.close()
        if work_base is not None and work_base is not image_input:
            work_base.close()
        release_memory()


def _failure_result(reason: str, method: str = METHOD_NAME) -> dict[str, Any]:
    """
    Standardized failure response when localization cannot isolate a valid lesion.
    Never produces fake bounding boxes or fabricated masks.
    """
    return {
        "localization_status": "failed",
        "bbox": None,
        "bbox_normalized": None,
        "mask_filename": None,
        "overlay_filename": None,
        "roi_filename": None,
        "candidate_area_pixels": 0,
        "candidate_area_percent": 0.0,
        "failure_reason": reason,
        "localization_method": method,
        "method_version": METHOD_VERSION,
        "disclaimer": RESEARCH_DISCLAIMER,
    }
