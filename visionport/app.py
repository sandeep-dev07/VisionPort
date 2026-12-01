"""VisionPort integrated Streamlit application: v0.1, v0.2, and v0.3."""
from pathlib import Path
from datetime import datetime
import json

import pandas as pd
import streamlit as st
from PIL import Image

from visionport.detector import load_model, run_detection
from visionport.benchmark import benchmark_image
from visionport.gpu_manager import get_device_options, get_device_info

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "yolov8n.pt"
RESULTS_DIR = ROOT / "results"
DETECTION_DIR = RESULTS_DIR / "detected_images"
RESULTS_DIR.mkdir(exist_ok=True)
DETECTION_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="VisionPort v0.1–v0.3",
    page_icon="🚗",
    layout="wide",
)


@st.cache_resource
def get_yolo_model(path_string):
    """Cache the model so it is not reloaded on every Streamlit interaction."""
    return load_model(path_string)


st.title("🚗 VisionPort")
st.subheader("GPU-Accelerated Traffic Object Detection")
st.caption("Deep Learning with Accelerated Computing | v0.1 – v0.3")

with st.sidebar:
    st.header("Project Configuration")
    confidence = st.slider("Detection confidence", 0.05, 0.95, 0.25, 0.05)
    image_size = st.selectbox("Inference image size", [320, 480, 640, 800], index=2)
    st.write("Model:", "YOLOv8n")
    st.write("Checkpoint:", str(MODEL_PATH.relative_to(ROOT)))

if not MODEL_PATH.exists():
    st.error(
        "YOLO checkpoint is missing. Download yolov8n.pt and place it inside "
        "the models folder."
    )
    st.stop()

try:
    model = get_yolo_model(str(MODEL_PATH))
except Exception as exc:
    st.exception(exc)
    st.stop()

device_info = get_device_info()
device_options = get_device_options()

st.markdown(
    f"**CUDA available:** {'Yes' if device_info['cuda_available'] else 'No'}  |  "
    f"**GPU:** {device_info['gpu_name'] or 'Not detected'}"
)

uploaded_file = st.file_uploader(
    "Upload an Indian traffic image",
    type=["jpg", "jpeg", "png"],
)

tab1, tab2, tab3 = st.tabs([
    "v0.1 Basic Detection",
    "v0.2 Baseline Measurement",
    "v0.3 GPU Inference",
])

if uploaded_file is None:
    st.info("Upload one traffic image to use the three integrated modules.")
else:
    image = Image.open(uploaded_file).convert("RGB")

    with tab1:
        st.header("v0.1 – Basic Object Detection")
        st.image(image, caption="Input traffic image", use_container_width=True)
        if st.button("Run Object Detection", key="detect"):
            with st.spinner("Running YOLO inference..."):
                annotated, detections, _ = run_detection(
                    model, image, "cpu", confidence, image_size
                )
            st.image(annotated, caption="Detected objects", use_container_width=True)
            if detections:
                st.dataframe(pd.DataFrame(detections), use_container_width=True)
            else:
                st.warning("No objects were detected at the selected confidence.")
            output_path = DETECTION_DIR / (
                f"detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            )
            annotated.save(output_path)
            st.success(f"Annotated image saved to: {output_path.relative_to(ROOT)}")

    with tab2:
        st.header("v0.2 – Baseline Performance Measurement")
        st.write("This tab measures the selected image repeatedly on the CPU.")
        measured_runs = st.number_input(
            "Measured inference runs", min_value=5, max_value=100, value=20, step=5
        )
        if st.button("Run CPU Baseline Benchmark", key="cpu_benchmark"):
            with st.spinner("Warming up and measuring CPU inference..."):
                report = benchmark_image(
                    model, image, "cpu", confidence, image_size,
                    warmup_runs=3, measured_runs=int(measured_runs)
                )
            st.session_state["cpu_report"] = report
            st.json({k: v for k, v in report.items() if k != "individual_latencies_ms"})

            csv_path = RESULTS_DIR / "baseline_report.csv"
            pd.DataFrame([{
                k: v for k, v in report.items()
                if k != "individual_latencies_ms"
            }]).to_csv(csv_path, index=False)

            json_path = RESULTS_DIR / "baseline_report.json"
            json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            st.success("CPU baseline CSV and JSON reports saved in results/.")

            st.download_button(
                "Download baseline CSV",
                data=csv_path.read_bytes(),
                file_name="baseline_report.csv",
                mime="text/csv",
            )

    with tab3:
        st.header("v0.3 – GPU Inference")
        st.write("Select the compute device. GPU is offered only when CUDA is available.")
        selected_device = st.selectbox(
            "Inference device",
            options=device_options,
            index=1 if "cuda:0" in device_options else 0,
            key="inference_device",
        )

        if selected_device == "cpu":
            st.info("CPU selected. This is not GPU acceleration.")
        else:
            st.success(
                f"GPU selected: {device_info['gpu_name']} "
                f"({device_info['gpu_memory_gb']} GB total memory)"
            )

        if st.button("Run Device Inference", key="device_inference"):
            with st.spinner(f"Running inference on {selected_device}..."):
                annotated, detections, _ = run_detection(
                    model, image, selected_device, confidence, image_size
                )
            st.image(annotated, caption=f"Detection output on {selected_device}",
                     use_container_width=True)
            if detections:
                st.dataframe(pd.DataFrame(detections), use_container_width=True)

        if st.button("Benchmark Selected Device", key="device_benchmark"):
            with st.spinner(f"Benchmarking {selected_device}..."):
                report = benchmark_image(
                    model, image, selected_device, confidence, image_size,
                    warmup_runs=3, measured_runs=20
                )
            st.session_state["device_report"] = report
            st.json({k: v for k, v in report.items() if k != "individual_latencies_ms"})

            comparison_path = RESULTS_DIR / f"benchmark_{selected_device.replace(':', '')}.json"
            comparison_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            st.success(f"Device benchmark saved to {comparison_path.relative_to(ROOT)}")

st.divider()
st.caption("VisionPort teaching prototype | v0.1 Detection • v0.2 Benchmark • v0.3 GPU Inference")