# DXNN Model Compilation Guide

This guide explains how to compile an ONNX model to DXNN format for DEEPX M1 NPU.

## Prerequisites

- Docker Desktop installed
- DEEPX compiler Docker image (`deepx-compiler`)
- ONNX model file (opset 21 recommended)
- Calibration images (at least 1)

## Step 1: Prepare the Docker Environment

The DEEPX compiler runs inside a Docker container. Make sure the container is running:

```bash
# Check if container is running
docker ps | grep deepx-compiler

# If not running, start it (adjust paths as needed)
docker run -d --name deepx-compiler \
    -v /path/to/models:/models \
    deepx-compiler-image
```

## Step 2: Prepare the ONNX Model

Ensure your ONNX model uses opset 21. You can convert using:

```python
import onnx
from onnx import version_converter

model = onnx.load("model.onnx")
converted = version_converter.convert_version(model, 21)
onnx.save(converted, "model_opset21.onnx")
```

## Step 3: Create Configuration File

Create a JSON configuration file with input specifications and preprocessing:

```json
{
  "inputs": {
    "images": [1, 3, 640, 640]
  },
  "calibration_num": 1,
  "calibration_method": "ema",
  "default_loader": {
    "dataset_path": "/models/calibration_dataset",
    "file_extensions": ["jpeg", "jpg", "png"],
    "preprocessings": [
      {"resize": {"width": 640, "height": 640}},
      {"convertColor": {"form": "BGR2RGB"}},
      {"div": {"x": 255.0}},
      {"transpose": {"axis": [2, 0, 1]}},
      {"expandDim": {"axis": 0}}
    ]
  }
}
```

### Configuration Options

| Field | Description |
|-------|-------------|
| `inputs` | Dictionary mapping input names to shapes |
| `calibration_num` | Number of calibration images to use |
| `calibration_method` | Calibration method: `ema`, `minmax`, etc. |
| `default_loader.dataset_path` | Path to calibration images |
| `default_loader.file_extensions` | Supported image formats |
| `default_loader.preprocessings` | List of preprocessing operations |

### Preprocessing Operations

| Operation | Description | Example |
|-----------|-------------|---------|
| `resize` | Resize image | `{"resize": {"width": 640, "height": 640}}` |
| `convertColor` | Color space conversion | `{"convertColor": {"form": "BGR2RGB"}}` |
| `div` | Divide by value (normalization) | `{"div": {"x": 255.0}}` |
| `normalize` | Mean/std normalization | `{"normalize": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}}` |
| `transpose` | Reorder dimensions | `{"transpose": {"axis": [2, 0, 1]}}` |
| `expandDim` | Add dimension | `{"expandDim": {"axis": 0}}` |
| `centercrop` | Center crop | `{"centercrop": {"width": 224, "height": 224}}` |

## Step 4: Prepare Calibration Dataset

Create a directory with sample images for calibration:

```bash
mkdir -p /models/calibration_dataset
cp sample_image.jpg /models/calibration_dataset/
```

The calibration dataset is used for quantization. More diverse images generally produce better results.

## Step 5: Run Compilation

Execute the compiler:

```bash
docker exec deepx-compiler /build/dx_com_M1_v2.1.0-rc.4/dx_com/dx_com \
    -m /models/kbest_opset21.onnx \
    -c /models/kbest_opset21.json \
    -o /models/output \
    --opt_level 1
```

### Compiler Arguments

| Argument | Description |
|----------|-------------|
| `-m, --model_path` | Path to ONNX model file |
| `-c, --config_path` | Path to JSON configuration file |
| `-o, --output_dir` | Output directory for compiled model |
| `--opt_level` | Optimization level (0 or 1). Level 1 is slower but produces faster inference |
| `--gen_log` | Generate detailed log file |
| `--aggressive_partitioning` | Maximize NPU operations |

## Step 6: Verify Output

After successful compilation, you'll find the `.dxnn` file in the output directory:

```bash
ls -la /models/output/
# Should show: kbest_opset21.dxnn
```

## Compilation Output

The compiler will show progress and information about embedded preprocessing:

```
[INFO] - Inserting preprocessing operations to NPU graph: 1 nodes added
[INFO] - Added nodes: Div(x=255.0)
[INFO] - Skipped nodes (cannot be inserted in NPU graph): resize, convertColor, transpose, expandDim
```

**Important**: Only `div` is embedded in the NPU graph. Other preprocessing (resize, color conversion, transpose) must be done at runtime.

## Troubleshooting

### Error: Dataset Path does not exist

```
DatasetPathError: Given Dataset Path ./calibration_dataset does not exist
```

**Solution**: Use absolute path in config or ensure the path exists inside the Docker container.

### Error: Invalid optimization level

```
error: argument --opt_level: invalid choice: 2 (choose from 0, 1)
```

**Solution**: Use `--opt_level 0` or `--opt_level 1` only.

### Error: Input shapes not defined

```
KeyError 'You Must define input shapes in json Config file'
```

**Solution**: Add the `inputs` section to your JSON config with correct input names and shapes.

## Example: Full Compilation Command

```bash
# Copy files to Docker container
docker cp model.onnx deepx-compiler:/models/
docker cp config.json deepx-compiler:/models/
docker exec deepx-compiler mkdir -p /models/calibration_dataset
docker cp sample.jpg deepx-compiler:/models/calibration_dataset/

# Run compilation
docker exec deepx-compiler /build/dx_com_M1_v2.1.0-rc.4/dx_com/dx_com \
    -m /models/model.onnx \
    -c /models/config.json \
    -o /models/output \
    --opt_level 1

# Copy result back
docker cp deepx-compiler:/models/output/model.dxnn ./
```

## Next Steps

After compilation, proceed to [DEPLOYMENT.md](DEPLOYMENT.md) for deployment instructions.
