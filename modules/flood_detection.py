
import torch
import numpy as np
from PIL import Image
from functools import lru_cache
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
import torch.nn.functional as F


MODEL_NAME = "nvidia/segformer-b0-finetuned-ade-512-512"


@lru_cache(maxsize=1)
def load_model():
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_NAME)
    model.eval()
    return processor, model


def detect_flood(image):
    try:
        if not isinstance(image, Image.Image):
            image = Image.open(image)

        image = image.convert("RGB")
        processor, model = load_model()

        inputs = processor(images=image, return_tensors="pt")

        with torch.no_grad():
            outputs = model(**inputs)

        logits = F.interpolate(
            outputs.logits,
            size=(image.height, image.width),
            mode="bilinear",
            align_corners=False
        )

        predictions = logits.argmax(dim=1)[0].cpu().numpy()
        labels = model.config.id2label

        water_classes = [
            int(index) for index, name in labels.items()
            if any(word in str(name).lower()
                   for word in ["water", "river", "sea", "lake", "ocean"])
        ]

        if not water_classes:
            return {
                "success": False,
                "message": "No water-related class found in the model."
            }

        mask = np.isin(predictions, water_classes)
        percentage = float(mask.mean() * 100)

        overlay = np.array(image).copy()
        overlay[mask] = (
            0.3 * overlay[mask] + 0.7 * np.array([0, 100, 255])
        ).astype(np.uint8)

        return {
            "success": True,
            "overlay": Image.fromarray(overlay),
            "mask": Image.fromarray((mask * 255).astype(np.uint8)),
            "water_percentage": round(percentage, 2),
            "water_classes": [labels[i] for i in water_classes],
            "message": "Preliminary water-region segmentation completed."
        }

    except Exception as e:
        return {
            "success": False,
            "message": str(e)
        }
