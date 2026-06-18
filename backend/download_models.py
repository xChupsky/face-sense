"""
Download Face Detection Models
Downloads from various sources
"""
import urllib.request
import os

model_dir = os.path.dirname(os.path.abspath(__file__))

# Try different YOLOv8 Face models
urls_yolov8 = [
    'https://github.com/LaFeuilleRouge/yolov8-face.onnx/releases/download/v1.0/yolov8n.onnx',
    'https://huggingface.co/Asymmetricfinity/face-detection-yolov8n/resolve/main/yolov8n.onnx',
    'https://huggingface.co/Bingsu/adversarial_patches_yolov8/resolve/main/yolov8n.onnx',
]

# OpenCV DNN model
urls_opencv = [
    ('https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt', 'deploy.prototxt'),
    ('https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples/master/face_detector/opencv_face_detector.caffemodel', 'opencv_face_detector.caffemodel'),
]

print("=" * 60)
print("Downloading Face Detection Models")
print("=" * 60)

# Download YOLOv8
print("\n[YOLOv8] Downloading YOLOv8 Face model...")
yolo_path = os.path.join(model_dir, 'yolov8n.onnx')

for url in urls_yolov8:
    if os.path.exists(yolo_path):
        os.remove(yolo_path)
    print(f"  Trying: {url}")
    try:
        urllib.request.urlretrieve(url, yolo_path)
        size = os.path.getsize(yolo_path)
        print(f"  Downloaded: {size} bytes")
        if size > 10000:  # Valid ONNX model should be > 10KB
            print("  [OK] Valid YOLOv8 model!")
            break
        else:
            print("  [WARN] File too small, trying next...")
            os.remove(yolo_path)
    except Exception as e:
        print(f"  [FAIL] {e}")

if not os.path.exists(yolo_path) or os.path.getsize(yolo_path) < 10000:
    print("  [INFO] YOLOv8 model download failed")
    print("  [INFO] Manual download: https://github.com/LaFeuilleRouge/yolov8-face.onnx")

# Download OpenCV DNN
print("\n[OpenCV DNN] Downloading OpenCV DNN model...")
prototxt_path = os.path.join(model_dir, 'deploy.prototxt')
caffemodel_path = os.path.join(model_dir, 'opencv_face_detector.caffemodel')

for url, filename in urls_opencv:
    dest = os.path.join(model_dir, filename)
    print(f"  Downloading: {filename}")
    try:
        urllib.request.urlretrieve(url, dest)
        size = os.path.getsize(dest)
        print(f"  Downloaded: {size} bytes")
    except Exception as e:
        print(f"  Failed: {e}")

print("\n" + "=" * 60)
print("Download complete!")
print("=" * 60)

# List all model files
print("\nModel files in models/ directory:")
for f in os.listdir(model_dir):
    path = os.path.join(model_dir, f)
    if os.path.isfile(path):
        size = os.path.getsize(path)
        print(f"  {f}: {size} bytes")