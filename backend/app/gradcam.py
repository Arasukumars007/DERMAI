
from io import BytesIO
import base64
import gc
import logging

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError

from .ai_model import DEVICE, MODEL_VERSION, load_model, transform
from .memory_utils import release_memory

logger = logging.getLogger("dermai.gradcam")
_ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


def generate_gradcam(image_bytes: bytes):
    logger.info("generate_gradcam start (%d bytes)", len(image_bytes))
    original_224 = None
    result_image = None
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            fmt = str(img.format or "").upper()
            if fmt and fmt not in _ALLOWED_FORMATS:
                raise ValueError(f"Unsupported image format '{fmt}'. Upload JPEG, PNG, or WEBP.")
            transposed = ImageOps.exif_transpose(img)
            rgb = transposed if transposed.mode == "RGB" else transposed.convert("RGB")
            original_224 = rgb.resize((224, 224))
            input_tensor = transform(rgb).unsqueeze(0).to(DEVICE)
            if rgb is not transposed and rgb is not img:
                rgb.close()
            if transposed is not img:
                transposed.close()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid or unsupported image file.") from exc

    model, classes = load_model()
    model.eval()

    feat_prev = act = pooled = output = probabilities = None
    try:
        # Compute backbone features[:-1] without autograd to cut Grad-CAM memory
        with torch.no_grad():
            feat_prev = model.features[:-1](input_tensor)

        with torch.enable_grad():
            feat_prev = feat_prev.detach().requires_grad_(True)
            act = model.features[-1](feat_prev)
            act.retain_grad()
            pooled = model.avgpool(act)
            output = model.classifier(torch.flatten(pooled, 1))
            probabilities = torch.softmax(output.detach(), dim=1)

            predicted_index = int(output.detach().argmax(dim=1).item())
            score = output[0, predicted_index]
            score.backward()

        weights = act.grad.detach().mean(dim=(2, 3), keepdim=True)
        cam = (weights * act.detach()).sum(dim=1, keepdim=True)

        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        )

        cam = cam.squeeze().cpu().numpy()
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        heatmap = np.zeros((224, 224, 3), dtype=np.uint8)
        heatmap[:, :, 0] = (cam * 255).astype(np.uint8)
        heatmap[:, :, 1] = ((1 - cam) * 100).astype(np.uint8)

        original_array = np.array(original_224)

        overlay = (
            0.6 * original_array + 0.4 * heatmap
        ).clip(0, 255).astype(np.uint8)

        result_image = Image.fromarray(overlay)

        buffer = BytesIO()
        result_image.save(buffer, format="PNG", compress_level=3)

        encoded_image = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

        class_probs = {
            classes[i]: round(float(probabilities[0, i].item()), 6)
            for i in range(len(classes))
        }
        top_predictions = [
            {"class": cls_name, "probability": prob}
            for cls_name, prob in sorted(class_probs.items(), key=lambda kv: kv[1], reverse=True)[:3]
        ]

        logger.info("generate_gradcam complete: class=%s", classes[predicted_index])
        return {
            "predicted_class": classes[predicted_index],
            "confidence": round(
                float(probabilities[0, predicted_index].item()), 6
            ),
            "top_predictions": top_predictions,
            "gradcam_image": encoded_image,
            "model": "EfficientNet-B0",
            "model_version": MODEL_VERSION,
            "target_layer": "features[-1]",
        }

    finally:
        if original_224 is not None:
            original_224.close()
        if result_image is not None:
            result_image.close()
        feat_prev = act = pooled = output = probabilities = None
        model.zero_grad(set_to_none=True)
        release_memory()
