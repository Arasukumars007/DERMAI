
from functools import lru_cache
import hashlib
from io import BytesIO
import os
from pathlib import Path
import threading
import time
from urllib.parse import urlparse
import urllib.request

import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models, transforms

if os.getenv("TORCH_NUM_THREADS"):
    try:
        torch.set_num_threads(max(1, int(os.getenv("TORCH_NUM_THREADS", "1"))))
    except Exception:
        pass

DEFAULT_CHECKPOINT_SHA256 = "9259c28fab8195b6fcbe5b8186d295fc50adf3376f66945fe55d1f48b6eb9afe"
MAX_CHECKPOINT_BYTES = 100 * 1024 * 1024  # 100 MB hard download cap
CHECKPOINT_DOWNLOAD_TIMEOUT_SEC = 60
_DOWNLOAD_LOCK = threading.Lock()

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

    with _DOWNLOAD_LOCK:
        if CHECKPOINT_PATH.is_file():
            return CHECKPOINT_PATH
        CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = CHECKPOINT_PATH.with_suffix(".pth.tmp")
        hasher = hashlib.sha256()
        total_bytes = 0
        try:
            with urllib.request.urlopen(download_url, timeout=CHECKPOINT_DOWNLOAD_TIMEOUT_SEC) as resp:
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
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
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
def load_model():
    ckpt_path = _ensure_checkpoint()

    checkpoint = torch.load(
        ckpt_path,
        map_location=DEVICE,
        weights_only=True,
    )

    classes = checkpoint["classes"]
    class_to_idx = checkpoint["class_to_idx"]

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

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    return model, classes


# --------------------------------------------------
# PREDICT SKIN IMAGE
# --------------------------------------------------

def predict_skin_image(image_bytes: bytes):
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            input_tensor = transform(image).unsqueeze(0)

    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid or unsupported image file.") from exc

    model, classes = load_model()
    input_tensor = input_tensor.to(DEVICE)

    t0 = time.perf_counter()
    with torch.inference_mode():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    with _TELEMETRY_LOCK:
        _INFERENCE_STATS["total_inferences"] += 1
        _INFERENCE_STATS["total_inference_ms"] += elapsed_ms
        _INFERENCE_STATS["last_inference_ms"] = elapsed_ms

    predicted_index = int(torch.argmax(probabilities).item())

    class_probabilities = {
        classes[i]: round(float(probabilities[i].item()), 6)
        for i in range(len(classes))
    }
    top_predictions = [
        {"class": cls_name, "probability": prob}
        for cls_name, prob in sorted(class_probabilities.items(), key=lambda kv: kv[1], reverse=True)[:3]
    ]

    return {
        "model": "EfficientNet-B0",
        "model_version": MODEL_VERSION,
        "predicted_class": classes[predicted_index],
        "confidence": round(
            float(probabilities[predicted_index].item()), 6
        ),
        "class_probabilities": class_probabilities,
        "top_predictions": top_predictions,
        "inference_ms": elapsed_ms,
        "device": str(DEVICE),
        "research_notice": (
            "Experimental research prediction only. "
            "Not intended for clinical diagnosis."
        ),
    }
