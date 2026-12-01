"""YOLOv8 inference functions used by all VisionPort versions."""
from pathlib import Path
from ultralytics import YOLO
from PIL import Image
import numpy as np


def load_model(model_path):
    """Load a YOLO checkpoint once and return the model object."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}. "
            "Place yolov8n.pt in the models folder."
        )
    return YOLO(str(model_path))


def run_detection(model, image, device="cpu", confidence=0.25, image_size=640):
    """
    Run inference and return:
      1. RGB annotated image
      2. list of detections (class, confidence, box coordinates)
      3. raw Ultralytics result
    """
    if not isinstance(image, Image.Image):
        image = Image.open(image)

    image = image.convert("RGB")

    # Ultralytics accepts 'cpu' or '0' for the first CUDA GPU.
    yolo_device = "0" if str(device).startswith("cuda") else "cpu"

    results = model.predict(
        source=image,
        device=yolo_device,
        conf=confidence,
        imgsz=image_size,
        verbose=False,
    )

    result = results[0]
    annotated_bgr = result.plot()
    annotated_rgb = annotated_bgr[:, :, ::-1].copy()

    detections = []
    names = result.names

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls.item())
            score = float(box.conf.item())
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]

            detections.append({
                "class": names[class_id],
                "confidence": round(score, 4),
                "x1": round(x1, 1),
                "y1": round(y1, 1),
                "x2": round(x2, 1),
                "y2": round(y2, 1),
            })

    return Image.fromarray(annotated_rgb), detections, result
