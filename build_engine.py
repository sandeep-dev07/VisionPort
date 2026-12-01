
from pathlib import Path
import tensorrt as trt

# --------------------------------------------------
# VisionPort - TensorRT Engine Builder
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

onnx_path = BASE_DIR / "models" / "yolov8n.onnx"
engine_path = BASE_DIR / "models" / "yolov8n.engine"

# Check ONNX file
if not onnx_path.is_file():
    raise FileNotFoundError(
        f"ONNX model not found: {onnx_path}"
    )

# Initialize TensorRT
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)

print("TensorRT version:", trt.__version__)
print("Creating network...")

# Create network
network = builder.create_network(0)
parser = trt.OnnxParser(network, logger)

# Parse ONNX
print("Parsing ONNX:", onnx_path)

if not parser.parse_from_file(str(onnx_path)):
    for i in range(parser.num_errors):
        print(parser.get_error(i))

    raise RuntimeError("ONNX parsing failed.")

print("ONNX parsing successful.")

# --------------------------------------------------
# Builder configuration
# --------------------------------------------------

config = builder.create_builder_config()

# Workspace memory limit: 1 GB
config.set_memory_pool_limit(
    trt.MemoryPoolType.WORKSPACE,
    1 << 30
)

print("Using TensorRT default precision.")

# --------------------------------------------------
# Build engine
# --------------------------------------------------

print("\nBuilding TensorRT engine...")
print("This may take several minutes.")

serialized_engine = builder.build_serialized_network(
    network,
    config
)

if serialized_engine is None:
    raise RuntimeError(
        "TensorRT engine build failed. "
        "Check the TensorRT logs above."
    )

# --------------------------------------------------
# Save engine
# --------------------------------------------------

engine_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

engine_path.write_bytes(bytes(serialized_engine))

print("\nSUCCESS: TensorRT engine created!")
print("Engine location:", engine_path)

engine_size = engine_path.stat().st_size / (1024 * 1024)

print(f"Engine size: {engine_size:.2f} MB")
