
import json
import time
import platform
import statistics
from pathlib import Path

import cv2
import psutil
import torch
import pandas as pd
from ultralytics import YOLO

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "yolov8n.pt"
DATASET_DIR = BASE_DIR / "data" / "IDD_DATASET"
RESULT_DIR = BASE_DIR / "results"

IMAGE_SIZE = 640
CONFIDENCE = 0.25
WARMUP_RUNS = 10
MEASUREMENT_ROUNDS = 3
MAX_IMAGES = 200
DEVICE = 0

# ============================================================
# VALIDATION
# ============================================================

RESULT_DIR.mkdir(parents=True, exist_ok=True)

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not DATASET_DIR.is_dir():
    raise FileNotFoundError(f"Dataset folder not found: {DATASET_DIR}")

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable. Check your PyTorch GPU setup.")

image_paths = sorted(
    [
        p for p in DATASET_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    ],
    key=lambda p: p.name
)[:MAX_IMAGES]

if len(image_paths) < MAX_IMAGES:
    raise RuntimeError(
        f"Expected {MAX_IMAGES} images, but found only {len(image_paths)}."
    )

print("=" * 60)
print("VISIONPORT - INFERENCE BASELINE EVALUATION")
print("=" * 60)
print(f"Operating system : {platform.system()} {platform.release()}")
print(f"Python           : {platform.python_version()}")
print(f"PyTorch          : {torch.__version__}")
print(f"GPU              : {torch.cuda.get_device_name(DEVICE)}")
print(f"Dataset images   : {len(image_paths)}")
print(f"Image size       : {IMAGE_SIZE}")
print(f"Warm-up runs     : {WARMUP_RUNS}")
print(f"Measurement runs : {MEASUREMENT_ROUNDS}")
print("=" * 60)

# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading YOLOv8n model...")
model = YOLO(str(MODEL_PATH))

# ============================================================
# SYSTEM MEMORY
# ============================================================

process = psutil.Process()
ram_before_mb = process.memory_info().rss / (1024 ** 2)

# ============================================================
# WARM-UP
# ============================================================

print(f"\nRunning {WARMUP_RUNS} warm-up inferences...")

for i in range(WARMUP_RUNS):
    result = model.predict(
        source=str(image_paths[i % len(image_paths)]),
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE,
        device=DEVICE,
        verbose=False,
        save=False
    )
    del result

torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats(DEVICE)

print("Warm-up completed.")

# ============================================================
# BENCHMARK
# ============================================================

all_round_latencies = []
final_predictions = []

print("\nStarting benchmark...")

for round_number in range(1, MEASUREMENT_ROUNDS + 1):
    print(f"\nRound {round_number}/{MEASUREMENT_ROUNDS}")

    round_latencies = []
    round_predictions = []

    for index, image_path in enumerate(image_paths, start=1):
        torch.cuda.synchronize()
        start_time = time.perf_counter()

        results = model.predict(
            source=str(image_path),
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            device=DEVICE,
            verbose=False,
            save=False
        )

        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        round_latencies.append(elapsed_ms)

        result = results[0]
        boxes = result.boxes

        detections = []

        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                class_id = int(box.cls.item())
                detections.append({
                    "class_id": class_id,
                    "class_name": result.names[class_id],
                    "confidence": round(float(box.conf.item()), 4),
                    "bbox_xyxy": [
                        round(float(v), 2)
                        for v in box.xyxy[0].tolist()
                    ]
                })

        round_predictions.append({
            "image": image_path.name,
            "detections": detections
        })

        if index % 50 == 0:
            print(f"  Processed {index}/{len(image_paths)} images")

        del results

    all_round_latencies.extend(round_latencies)

    print(
        f"  Mean latency: {statistics.mean(round_latencies):.2f} ms"
    )

    if round_number == MEASUREMENT_ROUNDS:
        final_predictions = round_predictions

# ============================================================
# METRICS
# ============================================================

mean_latency = statistics.mean(all_round_latencies)
median_latency = statistics.median(all_round_latencies)
p95_latency = float(pd.Series(all_round_latencies).quantile(0.95))
total_time_seconds = sum(all_round_latencies) / 1000
throughput = len(all_round_latencies) / total_time_seconds

ram_after_mb = process.memory_info().rss / (1024 ** 2)
gpu_peak_allocated_mb = (
    torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2)
)
gpu_peak_reserved_mb = (
    torch.cuda.max_memory_reserved(DEVICE) / (1024 ** 2)
)

# ============================================================
# SAVE RESULTS
# ============================================================

summary = {
    "model": "YOLOv8n PyTorch",
    "gpu": torch.cuda.get_device_name(DEVICE),
    "pytorch_version": torch.__version__,
    "dataset": DATASET_DIR.name,
    "images_per_round": len(image_paths),
    "measurement_rounds": MEASUREMENT_ROUNDS,
    "total_inferences": len(all_round_latencies),
    "image_size": IMAGE_SIZE,
    "confidence": CONFIDENCE,
    "mean_latency_ms": round(mean_latency, 2),
    "median_latency_ms": round(median_latency, 2),
    "p95_latency_ms": round(p95_latency, 2),
    "throughput_images_per_second": round(throughput, 2),
    "ram_before_mb": round(ram_before_mb, 2),
    "ram_after_mb": round(ram_after_mb, 2),
    "gpu_peak_allocated_mb": round(gpu_peak_allocated_mb, 2),
    "gpu_peak_reserved_mb": round(gpu_peak_reserved_mb, 2)
}

summary_path = RESULT_DIR / "benchmark_summary.csv"
predictions_path = RESULT_DIR / "predictions.json"

pd.DataFrame([summary]).to_csv(summary_path, index=False)

with open(predictions_path, "w", encoding="utf-8") as file:
    json.dump(final_predictions, file, indent=2)

print("\n" + "=" * 60)
print("BENCHMARK COMPLETED")
print("=" * 60)

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nSaved files:")
print(summary_path)
print(predictions_path)
