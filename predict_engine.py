
from pathlib import Path

import cv2
from ultralytics import YOLO

# --------------------------------------------------
# VisionPort - TensorRT Inference
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

# Model and image paths
engine_path = BASE_DIR / "models" / "yolov8n.engine"
original_model_path = BASE_DIR / "models" / "yolov8n.pt"
image_path = BASE_DIR / "sample_traffic_img.png"

# Output directory
output_dir = BASE_DIR / "runs" / "detect"
output_dir.mkdir(parents=True, exist_ok=True)

# Check required files
for file_path in [engine_path, original_model_path, image_path]:
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

# Load TensorRT engine
print("Loading TensorRT engine...")
model = YOLO(str(engine_path), task="detect")

# Retrieve original class names
print("Loading original YOLO model...")
original = YOLO(str(original_model_path))
class_names = original.names

# Run inference
print("\nRunning TensorRT inference...")

results = model.predict(
    source=str(image_path),
    imgsz=640,
    device=0,
    save=False,
    verbose=True,
)

# Process results
for result in results:

    result.names = class_names

    print("\nDetected objects:")

    if result.boxes is not None and len(result.boxes) > 0:

        ids, counts = result.boxes.cls.int().unique(
            return_counts=True
        )

        for class_id, count in zip(
            ids.tolist(), counts.tolist()
        ):
            print(f"{class_names[class_id]}: {count}")

    else:
        print("No objects detected.")

    # Generate annotated image
    annotated = result.plot()

    output_path = output_dir / "predict_named.jpg"

    cv2.imwrite(str(output_path), annotated)

    print("\nInference completed!")
    print("Annotated image:", output_path.resolve())
