
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models, transforms


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

CHECKPOINT_PATH = (
    PROJECT_DIR
    / "training"
    / "outputs"
    / "efficientnet_b0_best.pth"
)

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
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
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

    with torch.inference_mode():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    predicted_index = int(torch.argmax(probabilities).item())

    class_probabilities = {
        classes[i]: round(float(probabilities[i].item()), 6)
        for i in range(len(classes))
    }

    return {
        "model": "EfficientNet-B0",
        "predicted_class": classes[predicted_index],
        "confidence": round(
            float(probabilities[predicted_index].item()), 6
        ),
        "class_probabilities": class_probabilities,
        "device": str(DEVICE),
        "research_notice": (
            "Experimental research prediction only. "
            "Not intended for clinical diagnosis."
        ),
    }
