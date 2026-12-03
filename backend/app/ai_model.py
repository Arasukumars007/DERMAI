
from functools import lru_cache
import gc
import hashlib
from io import BytesIO
import logging
import os
from pathlib import Path
import threading
import time
import urllib.error
from urllib.parse import urlparse
import urllib.request

logger = logging.getLogger("dermai.ai")

import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models, transforms

from .memory_utils import release_memory

if os.getenv("TORCH_NUM_THREADS"):
    try:
        num_threads = max(1, int(os.getenv("TORCH_NUM_THREADS", "1")))
        torch.set_num_threads(num_threads)
        torch.set_num_interop_threads(1)
    except Exception:
        pass

DEFAULT_CHECKPOINT_SHA256 = "9259c28fab8195b6fcbe5b8186d295fc50adf3376f66945fe55d1f48b6eb9afe"
TRUSTED_HF_HOSTS = frozenset({"huggingface.co", "www.huggingface.co"})
MAX_CHECKPOINT_BYTES = 100 * 1024 * 1024  # 100 MB hard download cap
CHECKPOINT_DOWNLOAD_TIMEOUT_SEC = 60
_DOWNLOAD_LOCK = threading.Lock()
_MODEL_LOAD_LOCK = threading.Lock()


class _TrustedOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Enforce HTTPS redirects and strip Authorization outside trusted huggingface.co hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlparse(newurl)
        if target.scheme.lower() != "https" or not target.netloc:
            raise ValueError("Redirect URL must use HTTPS.")
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        target_host = (target.hostname or "").lower()
        if target_host not in TRUSTED_HF_HOSTS:
            for hdr_dict in (redirected.headers, redirected.unredirected_hdrs):
                for key in [k for k in list(hdr_dict.keys()) if k.lower() == "authorization"]:
                    hdr_dict.pop(key, None)
        return redirected

MODEL_VERSION = "1.0.0-efficientnet_b0_best"
_TELEMETRY_LOCK = threading.Lock()
_INFERENCE_STATS = {
    "total_inferences": 0,
    "total_inference_ms": 0.0,
    "last_inference_ms": None,
}


def get_inference_telemetry() -> dict:
    with _TELEMETRY_LOCK:
        count = _INFERENCE_STATS["total_inferences"]
        avg_ms = round(_INFERENCE_STATS["total_inference_ms"] / count, 2) if count else None
        return {
            "model_loaded": load_model.cache_info().currsize > 0,
            "model_name": "EfficientNet-B0",
            "model_version": MODEL_VERSION,
            "checkpoint_exists": CHECKPOINT_PATH.is_file(),
            "total_inferences": count,
            "avg_inference_ms": avg_ms,
            "last_inference_ms": _INFERENCE_STATS["last_inference_ms"],
        }


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

CHECKPOINT_PATH = Path(
    os.getenv(
        "MODEL_CHECKPOINT_PATH",
        str(PROJECT_DIR / "training" / "outputs" / "efficientnet_b0_best.pth"),
    )
)


def _ensure_checkpoint() -> Path:
    """Ensure local or configured HTTPS cloud checkpoint exists with mandatory SHA-256 verification."""
    if CHECKPOINT_PATH.is_file():
        return CHECKPOINT_PATH

    download_url = os.getenv("MODEL_CHECKPOINT_URL", "").strip()
    if not download_url:
        raise FileNotFoundError(
            f"Model checkpoint not found: {CHECKPOINT_PATH}. "
            "Provide training/outputs/efficientnet_b0_best.pth or set MODEL_CHECKPOINT_URL."
        )

    parsed = urlparse(download_url)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise ValueError("MODEL_CHECKPOINT_URL must be a valid HTTPS URL.")

    expected_sha = os.getenv("MODEL_CHECKPOINT_SHA256", DEFAULT_CHECKPOINT_SHA256).strip().lower()
    if len(expected_sha) != 64 or any(c not in "0123456789abcdef" for c in expected_sha):
        raise RuntimeError("MODEL_CHECKPOINT_SHA256 must be a valid 64-character hex SHA-256 digest.")

    hf_token = os.getenv("HF_TOKEN", "").strip()
    origin_host = (parsed.hostname or "").lower()
    headers = {"User-Agent": "DermAI-CheckpointLoader/1.0"}
    if hf_token and origin_host in TRUSTED_HF_HOSTS:
        headers["Authorization"] = f"Bearer {hf_token}"

    req = urllib.request.Request(download_url, headers=headers, method="GET")
    opener = urllib.request.build_opener(_TrustedOriginRedirectHandler())

    with _DOWNLOAD_LOCK:
        if CHECKPOINT_PATH.is_file():
            return CHECKPOINT_PATH
        logger.info(
            "Downloading checkpoint from https://%s%s -> %s",
            origin_host,
            parsed.path,
            CHECKPOINT_PATH.name,
        )
        CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = CHECKPOINT_PATH.with_suffix(".pth.tmp")
        hasher = hashlib.sha256()
        total_bytes = 0
        try:
            try:
                resp_ctx = opener.open(req, timeout=CHECKPOINT_DOWNLOAD_TIMEOUT_SEC)
            except urllib.error.HTTPError as http_exc:
                logger.error("Checkpoint HTTP error: status=%s host=%s", http_exc.code, origin_host)
                if http_exc.code in (401, 403):
                    raise RuntimeError(
                        f"Checkpoint download unauthorized (HTTP {http_exc.code}). "
                        "Verify HF_TOKEN read access for the private repository."
                    ) from None
                raise RuntimeError(f"Checkpoint download failed with HTTP {http_exc.code}.") from None

            with resp_ctx as resp:
                content_len = resp.headers.get("Content-Length")
                if content_len and int(content_len) > MAX_CHECKPOINT_BYTES:
                    raise RuntimeError(f"Checkpoint download exceeds {MAX_CHECKPOINT_BYTES} byte limit.")
                with open(tmp_path, "wb") as out:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        total_bytes += len(chunk)
                        if total_bytes > MAX_CHECKPOINT_BYTES:
                            raise RuntimeError(f"Checkpoint download exceeded {MAX_CHECKPOINT_BYTES} byte limit.")
                        hasher.update(chunk)
                        out.write(chunk)
            digest = hasher.hexdigest().lower()
            if digest != expected_sha:
                raise RuntimeError(f"Checkpoint SHA-256 mismatch: expected {expected_sha}, got {digest}")
            tmp_path.replace(CHECKPOINT_PATH)
            logger.info("Checkpoint downloaded and SHA-256 verified (%d bytes).", total_bytes)
        except Exception as exc:
            logger.error("Checkpoint download failed: %s", exc)
            tmp_path.unlink(missing_ok=True)
            raise
        finally:
            gc.collect()
    return CHECKPOINT_PATH

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# IMAGE PREPROCESSING
# Must match training/evaluation preprocessing
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@lru_cache(maxsize=1)
def _load_model_cached():
    ckpt_path = _ensure_checkpoint()
    logger.info("Loading EfficientNet-B0 checkpoint from %s (device=%s)", ckpt_path.name, DEVICE)

    try:
        checkpoint = torch.load(
            ckpt_path,
            map_location=DEVICE,
            weights_only=True,
            mmap=True,
        )
    except TypeError:
        checkpoint = torch.load(
            ckpt_path,
            map_location=DEVICE,
            weights_only=True,
        )

    classes = list(checkpoint["classes"])
    class_to_idx = dict(checkpoint["class_to_idx"])

    # Verify class mapping
    expected_classes = sorted(
        class_to_idx,
        key=class_to_idx.get,
    )

    if classes != expected_classes:
        raise ValueError("Checkpoint class mapping is inconsistent.")

    model = models.efficientnet_b0(weights=None)

    input_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(
        input_features,
        len(classes),
    )

    try:
        model.load_state_dict(checkpoint["model_state_dict"], assign=True)
    except TypeError:
        model.load_state_dict(checkpoint["model_state_dict"])
    del checkpoint

    model = model.to(DEVICE)
    model.requires_grad_(False)
    model.eval()
    release_memory()
    logger.info("EfficientNet-B0 model loaded and cached successfully.")

    return model, classes


def load_model():
    """Thread-safe singleton loader for the trained EfficientNet-B0 model."""
    if _load_model_cached.cache_info().currsize > 0:
        return _load_model_cached()
    with _MODEL_LOAD_LOCK:
        return _load_model_cached()


load_model.cache_info = _load_model_cached.cache_info
load_model.cache_clear = _load_model_cached.cache_clear


# --------------------------------------------------
# PREDICT SKIN IMAGE
# --------------------------------------------------

def predict_skin_image(image_bytes: bytes):
    logger.info("predict_skin_image start (%d bytes)", len(image_bytes))
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            transposed = ImageOps.exif_transpose(image)
            rgb = transposed if transposed.mode == "RGB" else transposed.convert("RGB")
            input_tensor = transform(rgb).unsqueeze(0)
            if rgb is not transposed and rgb is not image:
                rgb.close()
            if transposed is not image:
                transposed.close()

    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid or unsupported image file.") from exc
    finally:
        release_memory()

    model, classes = load_model()
    input_tensor = input_tensor.to(DEVICE)

    t0 = time.perf_counter()
    with torch.inference_mode():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    predicted_index = int(torch.argmax(probabilities).item())
    probs_list = [float(probabilities[i].item()) for i in range(len(classes))]
    del input_tensor, outputs, probabilities
    release_memory()

    with _TELEMETRY_LOCK:
        _INFERENCE_STATS["total_inferences"] += 1
        _INFERENCE_STATS["total_inference_ms"] += elapsed_ms
        _INFERENCE_STATS["last_inference_ms"] = elapsed_ms

    class_probabilities = {
        classes[i]: round(probs_list[i], 6)
        for i in range(len(classes))
    }
    top_predictions = [
        {"class": cls_name, "probability": prob}
        for cls_name, prob in sorted(class_probabilities.items(), key=lambda kv: kv[1], reverse=True)[:3]
    ]

    logger.info("predict_skin_image complete: class=%s conf=%.4f ms=%.2f", classes[predicted_index], probs_list[predicted_index], elapsed_ms)

    return {
        "model": "EfficientNet-B0",
        "model_version": MODEL_VERSION,
        "predicted_class": classes[predicted_index],
        "confidence": round(probs_list[predicted_index], 6),
        "class_probabilities": class_probabilities,
        "top_predictions": top_predictions,
        "inference_ms": elapsed_ms,
        "device": str(DEVICE),
        "research_notice": (
            "Experimental research prediction only. "
            "Not intended for clinical diagnosis."
        ),
    }
