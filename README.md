# opencv-server

An HTTP server that receives JPEG images and runs object detection using Tiny YOLOv2 (ONNX) via OpenCV DNN. Designed to accept image uploads from an ESP32-CAM or similar device.

## Dependencies

- **CMake** >= 3.14
- **OpenCV** >= 4.x (with DNN module)
- **cpp-httplib** (header-only, included in `includes/`)

### Install OpenCV (Ubuntu/Debian)

```bash
sudo apt install libopencv-dev
```

## Build

```bash
mkdir build && cd build
cmake ..
make
```

The binary is output to `build/opencv_server`.

## Model

The server expects the Tiny YOLOv2 ONNX model at:

```
models/tinyyolov2-8.onnx
```

Download it from the [ONNX Model Zoo](https://github.com/onnx/models/tree/main/validated/vision/object_detection_segmentation/tiny-yolov2):

```bash
wget -P models/ https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/tiny-yolov2/model/tinyyolov2-8.onnx
```

## Usage

Start the server:

```bash
./build/opencv_server
```

The server listens on port **8080**. Press **Enter** to stop it.

### Endpoints

| Method | Path      | Description                                      |
|--------|-----------|--------------------------------------------------|
| POST   | `/image`  | Submit a JPEG image for object detection         |
| GET    | `/health` | Health check — returns `200 OK`                  |

### Example: POST an image

```bash
curl -X POST http://localhost:8080/image \
     --data-binary @photo.jpg \
     -H "Content-Type: application/octet-stream"
```

Detected objects and their confidence scores are printed to stdout.

## Detected Classes

The model detects 20 VOC classes: aeroplane, bicycle, bird, boat, bottle, bus, car, cat, chair, cow, diningtable, dog, horse, motorbike, person, pottedplant, sheep, sofa, train, tvmonitor.
