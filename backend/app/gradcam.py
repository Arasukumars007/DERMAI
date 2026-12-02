
from io import BytesIO
import base64
import gc
import logging

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from .ai_model import DEVICE, MODEL_VERSION, load_model, transform

logger = logging.getLogger("dermai.gradcam")


def generate_gradcam(image_bytes: bytes):
    logger.info("generate_gradcam start (%d bytes)", len(image_bytes))
    with Image.open(BytesIO(image_bytes)) as img:
        image = ImageOps.exif_transpose(img).convert("RGB")
        original_224 = image.resize((224, 224))
        input_tensor = transform(image).unsqueeze(0).to(DEVICE)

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
        result_image.save(buffer, format="PNG")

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
        feat_prev = act = pooled = output = probabilities = None
        model.zero_grad(set_to_none=True)
        gc.collect()
