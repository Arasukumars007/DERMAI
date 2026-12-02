"""
Experimental Lesion Localization Module for DermAI.

Provides computer-vision-based candidate skin lesion localization:
- Grayscale & luminance saliency analysis
- Gaussian smoothing to reduce skin texture and hair noise
- Adaptive Otsu thresholding for foreground separation
- Morphological closing (hole-filling) and opening (noise suppression)
- Connected component analysis with border-artifact rejection
- Bounding box, binary mask, visual overlay, and ROI extraction

LIMITATION & DISCLAIMER:
PAD-UFES-20 does not contain ground-truth segmentation masks or bounding-box
coordinates. This heuristic method provides experimental region proposal and
visualization for clinical decision support. It is NOT a supervised deep learning
segmentation model (e.g. U-Net / YOLO) and is NOT clinically validated.
"""

from io import BytesIO
from pathlib import Path
from typing import Any, Union
import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
import scipy.ndimage as ndi


METHOD_NAME = "Morphological-Otsu Saliency Localization (Experimental CV)"
METHOD_VERSION = "1.0.0-experimental"
RESEARCH_DISCLAIMER = (
    "Experimental heuristic lesion localization for research visualization only. "
    "PAD-UFES-20 dataset lacks ground-truth segmentation masks; this algorithm is "
    "not clinically certified and does not provide guaranteed lesion boundaries."
)

# Filtering parameters
MIN_AREA_PERCENT = 0.35    # Candidate must occupy at least 0.35% of image area
MAX_AREA_PERCENT = 90.0    # Candidate cannot occupy more than 90% (likely full frame/background)
BORDER_MARGIN_PIXELS = 4   # Candidate touching within 4px of frame edge is flagged as border artifact


def _compute_otsu_threshold(gray_arr: np.ndarray) -> int:
    """
    Computes Otsu's optimal binarization threshold via inter-class variance maximization.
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


def detect_lesion(
    image_input: Union[str, Path, bytes, Image.Image],
    output_dir: Union[str, Path, None] = None,
    base_filename: Union[str, None] = None,
) -> dict[str, Any]:
    """
    Performs experimental lesion localization.

    Parameters:
    - image_input: File path, bytes, or PIL Image.
    - output_dir: Optional directory to save mask, overlay, and roi images.
    - base_filename: Optional base name prefix for saved files.

    Returns:
    - localization_status: "success" or "failed"
    - bbox: [xmin, ymin, xmax, ymax] in original coordinates, or None on failure
    - bbox_normalized: [xmin/w, ymin/h, xmax/w, ymax/h] or None
    - mask_filename: filename of binary mask PNG (if output_dir provided)
    - overlay_filename: filename of visual overlay PNG (if output_dir provided)
    - roi_filename: filename of cropped ROI JPEG/PNG (if output_dir provided)
    - candidate_area_pixels: integer area of the localized region
    - candidate_area_percent: float percentage of image area
    - failure_reason: descriptive string if localization was unsuccessful
    - localization_method: method name string
    - disclaimer: research disclaimer
    """
    # 1. Load Image and standardize orientation
    if isinstance(image_input, Image.Image):
        orig_img = ImageOps.exif_transpose(image_input).convert("RGB")
    elif isinstance(image_input, (str, Path)):
        p = Path(image_input)
        if not p.is_file():
            return _failure_result(f"Image file not found: {p}")
        try:
            with Image.open(p) as loaded:
                orig_img = ImageOps.exif_transpose(loaded).convert("RGB")
        except Exception as e:
            return _failure_result(f"Failed to open image file: {e}")
    elif isinstance(image_input, (bytes, bytearray)):
        try:
            with Image.open(BytesIO(bytes(image_input))) as loaded:
                orig_img = ImageOps.exif_transpose(loaded).convert("RGB")
        except Exception as e:
            return _failure_result(f"Failed to decode image bytes: {e}")
    else:
        return _failure_result(f"Unsupported image_input type: {type(image_input)}")

    orig_w, orig_h = orig_img.size
    if orig_w < 32 or orig_h < 32:
        return _failure_result("Image resolution is too small for lesion localization.")

    # Bound working canvas to <=768px to prevent multi-megapixel CPU/memory spikes
    max_analysis_dim = 768
    if max(orig_w, orig_h) > max_analysis_dim:
        work_img = orig_img.copy()
        work_img.thumbnail((max_analysis_dim, max_analysis_dim), Image.Resampling.BILINEAR)
    else:
        work_img = orig_img

    work_w, work_h = work_img.size
    work_pixels = work_w * work_h

    # 2. Convert to Grayscale & Apply Gaussian Smoothing
    gray_img = work_img.convert("L")
    gray_arr = np.array(gray_img, dtype=np.float32)

    # Scale sigma according to working resolution
    sigma = max(1.5, min(work_w, work_h) / 120.0)
    smoothed = ndi.gaussian_filter(gray_arr, sigma=sigma)

    # 3. Compute Foreground Lesion Mask
    otsu_thresh = _compute_otsu_threshold(smoothed)
    raw_mask = smoothed < otsu_thresh

    filled = ndi.binary_fill_holes(raw_mask)
    struct_size = max(3, int(min(work_w, work_h) / 100))
    struct = np.ones((struct_size, struct_size), dtype=bool)
    opened = ndi.binary_opening(filled, structure=struct)
    closed = ndi.binary_closing(opened, structure=struct)

    # 4. Connected Component Analysis
    labeled, num_features = ndi.label(closed)
    if num_features == 0:
        return _failure_result("No foreground candidate regions identified after binarization.")

    candidates = []
    center_x, center_y = work_w / 2.0, work_h / 2.0
    diag_length = (work_w**2 + work_h**2) ** 0.5

    for label_id in range(1, num_features + 1):
        comp_mask = (labeled == label_id)
        area = int(np.sum(comp_mask))
        area_pct = float((area / work_pixels) * 100.0)

        touches_top = np.any(comp_mask[:BORDER_MARGIN_PIXELS, :])
        touches_bottom = np.any(comp_mask[-BORDER_MARGIN_PIXELS:, :])
        touches_left = np.any(comp_mask[:, :BORDER_MARGIN_PIXELS])
        touches_right = np.any(comp_mask[:, -BORDER_MARGIN_PIXELS:])
        touches_border = bool(touches_top or touches_bottom or touches_left or touches_right)

        rows, cols = np.where(comp_mask)
        ymin, ymax = int(np.min(rows)), int(np.max(rows))
        xmin, xmax = int(np.min(cols)), int(np.max(cols))

        comp_cx = (xmin + xmax) / 2.0
        comp_cy = (ymin + ymax) / 2.0
        dist_to_center = float(((comp_cx - center_x) ** 2 + (comp_cy - center_y) ** 2) ** 0.5)
        norm_dist_center = dist_to_center / (diag_length / 2.0 + 1e-6)

        comp_mean_lum = float(np.mean(gray_arr[comp_mask]))
        bg_mask = ~comp_mask
        bg_mean_lum = float(np.mean(gray_arr[bg_mask])) if np.any(bg_mask) else 255.0
        contrast_diff = abs(bg_mean_lum - comp_mean_lum)

        candidates.append({
            "label_id": label_id,
            "area": area,
            "area_pct": area_pct,
            "touches_border": touches_border,
            "bbox": [xmin, ymin, xmax, ymax],
            "norm_dist_center": norm_dist_center,
            "contrast_diff": contrast_diff,
        })

    # 5. Filter Candidates
    valid_candidates = [
        c for c in candidates
        if not c["touches_border"] and (MIN_AREA_PERCENT <= c["area_pct"] <= MAX_AREA_PERCENT)
    ]

    if not valid_candidates:
        small_interior = [
            c for c in candidates
            if not c["touches_border"] and c["area_pct"] >= 0.15
        ]
        if small_interior:
            valid_candidates = small_interior
        else:
            return _failure_result(
                "No reliable interior lesion candidate found. All detected regions either "
                "touch image borders (vignetting/shadow) or fall outside expected lesion size bounds."
            )

    best_candidate = min(
        valid_candidates,
        key=lambda c: (c["norm_dist_center"] * 1.5) - (min(c["contrast_diff"], 80.0) / 100.0)
    )

    best_mask_work = (labeled == best_candidate["label_id"])
    wxmin, wymin, wxmax, wymax = best_candidate["bbox"]
    scale_x = orig_w / work_w
    scale_y = orig_h / work_h

    xmin = int(round(wxmin * scale_x))
    ymin = int(round(wymin * scale_y))
    xmax = int(round(wxmax * scale_x))
    ymax = int(round(wymax * scale_y))

    pad_x = int((xmax - xmin) * 0.04)
    pad_y = int((ymax - ymin) * 0.04)
    roi_xmin = max(0, xmin - pad_x)
    roi_ymin = max(0, ymin - pad_y)
    roi_xmax = min(orig_w - 1, xmax + pad_x)
    roi_ymax = min(orig_h - 1, ymax + pad_y)

    w_pad_x = int((wxmax - wxmin) * 0.04)
    w_pad_y = int((wymax - wymin) * 0.04)
    w_roi_xmin = max(0, wxmin - w_pad_x)
    w_roi_ymin = max(0, wymin - w_pad_y)
    w_roi_xmax = min(work_w - 1, wxmax + w_pad_x)
    w_roi_ymax = min(work_h - 1, wymax + w_pad_y)

    bbox = [roi_xmin, roi_ymin, roi_xmax, roi_ymax]
    bbox_normalized = [
        round(roi_xmin / orig_w, 4),
        round(roi_ymin / orig_h, 4),
        round(roi_xmax / orig_w, 4),
        round(roi_ymax / orig_h, 4),
    ]

    # 7. Generate Visual Artifacts at bounded resolution
    mask_arr = np.zeros((work_h, work_w), dtype=np.uint8)
    mask_arr[best_mask_work] = 255
    mask_img = Image.fromarray(mask_arr, mode="L")

    tint_arr = np.zeros((work_h, work_w, 4), dtype=np.uint8)
    tint_arr[best_mask_work] = [220, 38, 38, 70]
    tint_layer = Image.fromarray(tint_arr, mode="RGBA")

    overlay_img = work_img.convert("RGBA")
    overlay_img = Image.alpha_composite(overlay_img, tint_layer).convert("RGB")

    draw = ImageDraw.Draw(overlay_img)
    line_width = max(2, int(min(work_w, work_h) / 200))
    draw.rectangle([w_roi_xmin, w_roi_ymin, w_roi_xmax, w_roi_ymax], outline="#0284c7", width=line_width + 1)
    draw.rectangle([w_roi_xmin, w_roi_ymin, w_roi_xmax, w_roi_ymax], outline="#06b6d4", width=line_width)

    roi_img = orig_img.crop((roi_xmin, roi_ymin, roi_xmax + 1, roi_ymax + 1))

    # 8. Save Artifacts if Output Directory is Specified
    mask_filename = None
    overlay_filename = None
    roi_filename = None

    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        prefix = base_filename or "lesion"

        mask_filename = f"{prefix}_mask.png"
        overlay_filename = f"{prefix}_overlay.png"
        roi_filename = f"{prefix}_roi.jpg"

        mask_img.save(out_path / mask_filename, format="PNG")
        overlay_img.save(out_path / overlay_filename, format="PNG")
        roi_img.save(out_path / roi_filename, format="JPEG", quality=95)

    return {
        "localization_status": "success",
        "bbox": bbox,
        "bbox_normalized": bbox_normalized,
        "mask_filename": mask_filename,
        "overlay_filename": overlay_filename,
        "roi_filename": roi_filename,
        "candidate_area_pixels": best_candidate["area"],
        "candidate_area_percent": round(best_candidate["area_pct"], 2),
        "failure_reason": None,
        "localization_method": METHOD_NAME,
        "method_version": METHOD_VERSION,
        "disclaimer": RESEARCH_DISCLAIMER,
    }


def _failure_result(reason: str) -> dict[str, Any]:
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
        "localization_method": METHOD_NAME,
        "method_version": METHOD_VERSION,
        "disclaimer": RESEARCH_DISCLAIMER,
    }
