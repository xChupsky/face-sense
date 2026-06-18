"""
Download YOLOv8 Face Detection Model
"""
import urllib.request
import os
import sys

def download_with_progress(url, dest_path):
    """Download file with progress reporting"""
    def report_progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            percent = min(100, downloaded * 100 / total_size)
            print(f"\rDownloading: {percent:.1f}% ({downloaded/1024/1024:.1f} MB)", end='', flush=True)

    print(f"Downloading from: {url}")
    print(f"To: {dest_path}")

    try:
        urllib.request.urlretrieve(url, dest_path, reporthook=report_progress)
        print(f"\nDownload complete!")
        print(f"File size: {os.path.getsize(dest_path) / 1024 / 1024:.2f} MB")
        return True
    except Exception as e:
        print(f"\nDownload failed: {e}")
        return False

# Model URLs (try different sources)
urls = [
    # YOLOv8n face detection from different sources
    "https://github.com/LaFeuilleRouge/yolov8-face.onnx/releases/download/v1.0/yolov8n.onnx",
    "https://huggingface.co/Asymmetricfinity/face-detection-yolov8n/resolve/main/yolov8n.onnx",
    "https://huggingface.co/Bingsu/adversarial_patches_yolov8/resolve/main/yolov8n.onnx",
    # Alternative: YOLOv8n from Ultralytics
    "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.onnx",
]

model_dir = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(model_dir, exist_ok=True)

dest_path = os.path.join(model_dir, 'yolov8n.onnx')

# Try each URL
for url in urls:
    print(f"\nTrying: {url}")
    if download_with_progress(url, dest_path):
        # Verify file is valid
        try:
            import onnxruntime as ort
            session = ort.InferenceSession(dest_path)
            print("Model is valid!")
            break
        except Exception as e:
            print(f"Model validation failed: {e}")
            os.remove(dest_path)
    else:
        print("Retrying with next URL...")

print("\nDone!")
