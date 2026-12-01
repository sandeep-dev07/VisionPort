"""
VisionPort Session: YOLO Inference Wrapper and Tensor Contracts
Install:
    pip install ultralytics torch pillow numpy
Run wrapper test:
    python yolo_inference_wrapper.py
Run wrapper test + ONNX export:
    python yolo_inference_wrapper.py --export
"""
from pathlib import Path
import argparse

import numpy as np
import torch
from PIL import Image, ImageDraw
from ultralytics import YOLO

# Project paths and settings
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "yolov8n.pt"
DATASET_PATH = BASE_DIR / "data" / "IDD_DATASET"
OUTPUT_DIR = BASE_DIR / "output" / "wrapper"

IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
MAX_DETECTIONS = 100
BATCH_SIZE = 3

# Force GPU if available; raise an error if CUDA is missing
if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA GPU not detected by PyTorch. Install the CUDA-enabled PyTorch build."
    )
DEVICE = "cuda:0"


class YOLOInferenceWrapper:
    """
    Input contract:
      images: float32 [B, 3, H, W], RGB, values in [0, 1]
      H and W must be multiples of 32.

    Output contract:
      detections: float32 [B, max_detections, 6]
        columns = x1, y1, x2, y2, confidence, class_id
      valid_counts: int64 [B], number of valid rows per image.
      Box coordinates refer to the input tensor's image canvas.
    """

    def __init__(
        self,
        model_path,
        device="cuda:0",
        conf=0.25,
        iou=0.45,
        max_detections=100,
    ):
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"Model not found: {model_path}")

        self.model = YOLO(str(model_path))
        self.device = device
        self.conf = conf
        self.iou = iou
        self.max_detections = max_detections

    def validate_input(self, images):
        if not isinstance(images, torch.Tensor):
            raise TypeError("Input must be a torch.Tensor.")

        if images.ndim != 4:
            raise ValueError("Expected [B, 3, H, W].")

        batch, channels, height, width = images.shape

        if batch < 1:
            raise ValueError("Batch size must be at least one.")

        if channels != 3:
            raise ValueError("Expected 3 RGB channels.")

        if height % 32 != 0 or width % 32 != 0:
            raise ValueError("Dimensions must be multiples of 32.")

        if images.dtype != torch.float32:
            raise TypeError("Input must be float32.")

        if not torch.isfinite(images).all():
            raise ValueError("Invalid tensor values.")

        if images.min().item() < 0.0 or images.max().item() > 1.0:
            raise ValueError("Values must be between 0 and 1.")

    @torch.inference_mode()
    def __call__(self, images):
        self.validate_input(images)

        # Move batch tensor onto the configured GPU device
        images = images.to(self.device, non_blocking=True)

        results = self.model.predict(
            source=images,
            conf=self.conf,
            iou=self.iou,
            max_det=self.max_detections,
            device=self.device,
            verbose=False,
        )

        batch = images.shape[0]

        detections = torch.zeros(
            (batch, self.max_detections, 6),
            dtype=torch.float32,
        )

        valid_counts = torch.zeros(
            (batch,),
            dtype=torch.int64,
        )

        for index, result in enumerate(results):
            if result.boxes is None or len(result.boxes) == 0:
                continue

            xyxy = result.boxes.xyxy.detach().cpu().to(torch.float32)
            confidence = result.boxes.conf.detach().cpu().to(torch.float32)
            class_id = result.boxes.cls.detach().cpu().to(torch.float32)

            rows = torch.cat(
                (
                    xyxy,
                    confidence.unsqueeze(1),
                    class_id.unsqueeze(1),
                ),
                dim=1,
            )

            count = min(rows.shape[0], self.max_detections)
            detections[index, :count] = rows[:count]
            valid_counts[index] = count

        return detections, valid_counts


def image_to_tensor(image_path, image_size):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((image_size, image_size))

    array = np.array(image)
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    tensor = tensor.to(torch.float32) / 255.0

    return tensor.unsqueeze(0).contiguous()


def export_onnx(model_path, image_size, device):
    model = YOLO(str(model_path))

    output_path = model.export(
        format="onnx",
        imgsz=image_size,
        opset=17,
        dynamic=False,
        simplify=False,
        half=False,
        device=device,
    )

    print("ONNX export completed:", output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--export",
        action="store_true",
        help="Export model to ONNX",
    )
    args = parser.parse_args()

    print("=" * 55)
    print("VISIONPORT - YOLO INFERENCE WRAPPER (GPU)")
    print("=" * 55)

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model missing: {MODEL_PATH}")

    if not DATASET_PATH.is_dir():
        raise FileNotFoundError(f"Dataset folder missing: {DATASET_PATH}")

    image_paths = sorted(
        [
            path
            for path in DATASET_PATH.iterdir()
            if path.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
        ],
        key=lambda path: (
            int(path.stem.split("_")[-1])
            if path.stem.split("_")[-1].isdigit()
            else path.stem
        ),
    )

    if not image_paths:
        raise FileNotFoundError(f"No images found in {DATASET_PATH}")

    image_paths = image_paths[:BATCH_SIZE]

    print("Model:", MODEL_PATH)
    print("Dataset:", DATASET_PATH)
    print("Images selected:", len(image_paths))
    print("Device:", DEVICE)
    print("GPU:", torch.cuda.get_device_name(0))

    wrapper = YOLOInferenceWrapper(
        MODEL_PATH,
        DEVICE,
        CONFIDENCE_THRESHOLD,
        IOU_THRESHOLD,
        MAX_DETECTIONS,
    )

    input_tensor = torch.cat(
        [image_to_tensor(path, IMAGE_SIZE) for path in image_paths],
        dim=0,
    )

    print("\nINPUT CONTRACT")
    print("Shape:", tuple(input_tensor.shape))
    print("Dtype:", input_tensor.dtype)
    print("Range:", (input_tensor.min().item(), input_tensor.max().item()))

    detections, valid_counts = wrapper(input_tensor)

    print("\nOUTPUT CONTRACT")
    print("Detections shape:", tuple(detections.shape))
    print("Detections dtype:", detections.dtype)
    print("Valid counts shape:", tuple(valid_counts.shape))
    print("Valid counts dtype:", valid_counts.dtype)

    print("\nDETECTION RESULTS")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths = []

    for image_index, image_path in enumerate(image_paths):
        count = valid_counts[image_index].item()

        print(f"\nImage: {image_path.name}")
        print("Objects detected:", count)

        annotated = (
            Image.open(image_path)
            .convert("RGB")
            .resize((IMAGE_SIZE, IMAGE_SIZE))
        )
        draw = ImageDraw.Draw(annotated)

        for i in range(count):
            x1, y1, x2, y2, conf, cls = detections[image_index, i].tolist()
            class_name = wrapper.model.names[int(cls)]

            print(
                f"{class_name}: {conf:.2f} "
                f"Box: ({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})"
            )

            label = f"{class_name} {conf:.2f}"
            draw.rectangle([x1, y1, x2, y2], outline="lime", width=2)
            draw.text((x1 + 4, max(0, y1 - 12)), label, fill="lime")

        output_path = OUTPUT_DIR / f"detected_{image_path.stem}.jpg"
        annotated.save(output_path)
        saved_paths.append(output_path)

    print("\nSAVING OUTPUT IMAGES")
    for path in saved_paths:
        print("Saved:", path)

    if args.export:
        export_onnx(MODEL_PATH, IMAGE_SIZE, DEVICE)

    print("\n" + "=" * 55)
    print("VISIONPORT INFERENCE COMPLETED")
    print("=" * 55)


if __name__ == "__main__":
    main()