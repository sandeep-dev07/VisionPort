
from pathlib import Path
import tensorrt as trt

# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

ONNX_FP32 = MODEL_DIR / "yolov8n.onnx"
ONNX_FP16 = MODEL_DIR / "yolov8n_fp16.onnx"

ENGINE_FP32 = MODEL_DIR / "yolov8n_fp32.engine"
ENGINE_FP16 = MODEL_DIR / "yolov8n_fp16.engine"

WORKSPACE_SIZE = 1 << 30  # 1 GB


# --------------------------------------------------
# TENSORRT INITIALIZATION
# --------------------------------------------------

logger = trt.Logger(trt.Logger.INFO)

print("=" * 55)
print("VISIONPORT - TENSORRT ENGINE BUILDER")
print("=" * 55)

print("TensorRT Version:", trt.__version__)

builder = trt.Builder(logger)

print("TensorRT Builder Created")


# --------------------------------------------------
# ENGINE BUILD FUNCTION
# --------------------------------------------------

def build_engine(onnx_path, engine_path, engine_name):

    print("\n" + "=" * 55)
    print(f"BUILDING {engine_name}")
    print("=" * 55)

    if not onnx_path.exists():
        raise FileNotFoundError(
            f"ONNX model not found: {onnx_path}"
        )

    # TensorRT 11 uses strongly typed networks.
    network_flags = 1 << int(
        trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED
    )

    network = builder.create_network(network_flags)

    print("Network Created")

    parser = trt.OnnxParser(network, logger)

    print("Reading ONNX Model:", onnx_path.name)

    with open(onnx_path, "rb") as model_file:
        model_data = model_file.read()

    success = parser.parse(model_data)

    if not success:
        print("ONNX Parsing Failed")

        for i in range(parser.num_errors):
            print(parser.get_error(i))

        raise RuntimeError(
            f"{engine_name} ONNX parsing failed"
        )

    print("ONNX Model Parsed Successfully")

    # Network information
    print("\nNETWORK INFORMATION")

    print("Number of Inputs:", network.num_inputs)

    for i in range(network.num_inputs):
        tensor = network.get_input(i)

        print("Input Name:", tensor.name)
        print("Input Shape:", tensor.shape)
        print("Input Type:", tensor.dtype)

    print("\nNETWORK OUTPUTS")

    print("Number of Outputs:", network.num_outputs)

    for i in range(network.num_outputs):
        tensor = network.get_output(i)

        print("Output Name:", tensor.name)
        print("Output Shape:", tensor.shape)
        print("Output Type:", tensor.dtype)

    # Builder configuration
    config = builder.create_builder_config()

    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE,
        WORKSPACE_SIZE
    )

    print("\nWorkspace Limit: 1 GB")

    # Build engine
    print(f"\nStarting {engine_name} Compilation...")

    serialized_engine = builder.build_serialized_network(
        network,
        config
    )

    if serialized_engine is None:
        raise RuntimeError(
            f"{engine_name} Engine Compilation Failed"
        )

    # Save engine
    engine_path.write_bytes(serialized_engine)

    print(f"\n{engine_name} Engine Created Successfully")
    print("Saved:", engine_path)

    print(
        "Engine Size:",
        round(engine_path.stat().st_size / (1024 * 1024), 2),
        "MB"
    )

    return serialized_engine


# --------------------------------------------------
# BUILD FP32 ENGINE
# --------------------------------------------------

serialized_fp32 = build_engine(
    ONNX_FP32,
    ENGINE_FP32,
    "FP32"
)


# --------------------------------------------------
# BUILD FP16 ENGINE
# --------------------------------------------------

serialized_fp16 = build_engine(
    ONNX_FP16,
    ENGINE_FP16,
    "FP16"
)


# --------------------------------------------------
# LOAD AND VERIFY ENGINES
# --------------------------------------------------

print("\n" + "=" * 55)
print("TENSORRT ENGINE VERIFICATION")
print("=" * 55)

runtime = trt.Runtime(logger)

def load_engine(engine_path, engine_name):

    with open(engine_path, "rb") as file:
        engine_data = file.read()

    engine = runtime.deserialize_cuda_engine(engine_data)

    if engine is None:
        raise RuntimeError(
            f"{engine_name} Engine Loading Failed"
        )

    print(f"\n{engine_name} Engine Loaded Successfully")

    return engine


engine_fp32 = load_engine(ENGINE_FP32, "FP32")
engine_fp16 = load_engine(ENGINE_FP16, "FP16")


# --------------------------------------------------
# INSPECT ENGINE TENSORS
# --------------------------------------------------

def inspect_engine(engine, engine_name):

    print("\n" + "-" * 40)
    print(engine_name)
    print("-" * 40)

    for i in range(engine.num_io_tensors):

        name = engine.get_tensor_name(i)
        shape = engine.get_tensor_shape(name)
        dtype = engine.get_tensor_dtype(name)
        mode = engine.get_tensor_mode(name)

        print("Tensor:", name)
        print("Shape:", shape)
        print("Data Type:", dtype)
        print("Mode:", mode)


inspect_engine(engine_fp32, "FP32 ENGINE")
inspect_engine(engine_fp16, "FP16 ENGINE")


# --------------------------------------------------
# ENGINE SIZE COMPARISON
# --------------------------------------------------

fp32_size = ENGINE_FP32.stat().st_size / (1024 * 1024)
fp16_size = ENGINE_FP16.stat().st_size / (1024 * 1024)

print("\n" + "=" * 55)
print("PRECISION COMPARISON")
print("=" * 55)

print("FP32 Engine Size:", round(fp32_size, 2), "MB")
print("FP16 Engine Size:", round(fp16_size, 2), "MB")

if fp32_size > 0:

    reduction = (
        (fp32_size - fp16_size) / fp32_size
    ) * 100

    print("Size Difference:", round(reduction, 2), "%")

print("\nTENSORRT ENGINE BUILD COMPLETED")
