"""
Shared memory-management and bounded image-loading helpers for DermAI backend.

Keeps high-resolution uploads within a strict 1600px working budget for CPU/RAM
efficiency on 512 MB cloud containers while preserving original coordinates.
"""

import ctypes
import gc
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Union

from PIL import Image, ImageOps

MAX_WORKING_IMAGE_DIM = 1600
_ORIENTATION_SWAP_TAGS = {5, 6, 7, 8}


@lru_cache(maxsize=1)
def _get_glibc_malloc_trim():
    """Return Linux glibc malloc_trim(0) callable when available, else None."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        trim_fn = libc.malloc_trim
        trim_fn.argtypes = [ctypes.c_size_t]
        trim_fn.restype = ctypes.c_int
        return trim_fn
    except Exception:
        return None


def release_memory() -> None:
    """Trigger Python garbage collection and return freed C/glibc heap arenas to OS."""
    gc.collect()
    trim_fn = _get_glibc_malloc_trim()
    if trim_fn is not None:
        try:
            trim_fn(0)
        except Exception:
            pass


def read_exif_oriented_size(img: Image.Image) -> tuple[int, int, int]:
    """Return (oriented_width, oriented_height, exif_orientation_tag) without decoding pixels."""
    w, h = img.size
    orientation = 1
    try:
        orientation = int(img.getexif().get(274, 1) or 1)
    except Exception:
        orientation = 1
    if orientation in _ORIENTATION_SWAP_TAGS:
        return h, w, orientation
    return w, h, orientation


def open_bounded_rgb(
    source: Union[str, Path, bytes, bytearray, Image.Image],
    max_dim: int = MAX_WORKING_IMAGE_DIM,
    draft_target: int | None = None,
    resampling: int = Image.Resampling.BILINEAR,
) -> tuple[Image.Image, int, int, str]:
    """
    Open an image cleanly, record its true EXIF-adjusted original resolution
    (orig_w, orig_h), and return an RGB PIL Image bounded to <= max_dim on the
    longest side without duplicating full-resolution pixel buffers.
    """
    if isinstance(source, Image.Image):
        orig_w, orig_h, _ = read_exif_oriented_size(source)
        fmt = str(getattr(source, "format", None) or "PIL").upper()
        work = ImageOps.exif_transpose(source)
        if work.mode != "RGB":
            work = work.convert("RGB")
        if max_dim and max(work.size) > max_dim:
            work = work.copy()
            work.thumbnail((max_dim, max_dim), resampling)
        return work, orig_w, orig_h, fmt

    src_arg = BytesIO(bytes(source)) if isinstance(source, (bytes, bytearray)) else source
    with Image.open(src_arg) as loaded:
        fmt = str(loaded.format or "UNKNOWN").upper()
        orig_w, orig_h, orientation = read_exif_oriented_size(loaded)

        # For JPEGs larger than draft target, ask libjpeg to decode a downscaled DCT
        # pyramid directly, avoiding full 12MP decode RAM.
        target = draft_target or max_dim
        if fmt == "JPEG" and target and max(loaded.size) > target:
            try:
                loaded.draft("RGB", (target, target))
            except Exception:
                pass

        if orientation != 1:
            transposed = ImageOps.exif_transpose(loaded)
        else:
            loaded.load()
            transposed = loaded

        if transposed.mode != "RGB":
            rgb = transposed.convert("RGB")
            if transposed is not loaded:
                transposed.close()
        elif transposed is loaded:
            rgb = loaded.copy()
        else:
            rgb = transposed

    if max_dim and max(rgb.size) > max_dim:
        rgb.thumbnail((max_dim, max_dim), resampling)

    return rgb, orig_w, orig_h, fmt
