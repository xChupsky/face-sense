"""
DNN-Based Face Detection Module
MediaPipe and YOLOv8 Face implementations
"""

import cv2
import numpy as np
from typing import List, Dict, Optional
import time
import os

class MediaPipeFaceDetector:
    """
    Face Detection using Google MediaPipe
    Very accurate, fast, and robust to various conditions
    """

    def __init__(self):
        self.mp_face_detection = None
        self.mp_drawing_utils = None
        self.mp_drawing_styles = None
        self.available = False
        self._init_mediapipe()

    def _init_mediapipe(self):
        """Initialize MediaPipe face detection"""
        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision

            # Initialize MediaPipe FaceDetector
            base_options = python.BaseOptions(model_asset_path='face_detection_front.tflite')
            options = vision.FaceDetectorOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                min_detection_confidence=0.5
            )
            self.detector = vision.FaceDetector.create_from_options(options)

            self.available = True
            print("[MediaPipe] Face detector initialized successfully")

        except ImportError:
            print("[MediaPipe] MediaPipe not installed. Install with: pip install mediapipe")
            self.available = False
        except Exception as e:
            print(f"[MediaPipe] Initialization failed: {e}")
            self.available = False

    def detect(self, image: np.ndarray) -> Dict:
        """
        Detect faces using MediaPipe

        Args:
            image: BGR image from OpenCV

        Returns:
            Dictionary with faces, count, and processing time
        """
        start_time = time.time()

        if not self.available:
            return {
                'faces': [],
                'count': 0,
                'processing_time_ms': 0,
                'method': 'mediapipe',
                'error': 'MediaPipe not available'
            }

        try:
            # MediaPipe expects RGB numpy array
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Create MediaPipe Image
            import mediapipe as mp
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

            # Process the image
            results = self.detector.detect(mp_image)

            faces = []
            h, w = image.shape[:2]

            if results.detections:
                for detection in results.detections:
                    # Get bounding box
                    bbox = detection.bounding_box
                    confidence = detection.categories[0].score

                    # Convert to absolute coordinates
                    x = int(bbox.origin_x)
                    y = int(bbox.origin_y)
                    width = int(bbox.width)
                    height = int(bbox.height)

                    faces.append({
                        'x': max(0, x),
                        'y': max(0, y),
                        'width': width,
                        'height': height,
                        'confidence': round(float(confidence), 2),
                        'center_x': int(x + width // 2),
                        'center_y': int(y + height // 2)
                    })

            processing_time = (time.time() - start_time) * 1000

            return {
                'faces': faces,
                'count': len(faces),
                'processing_time_ms': round(processing_time, 2),
                'method': 'mediapipe'
            }

        except Exception as e:
            print(f"[MediaPipe] Detection error: {e}")
            return {
                'faces': [],
                'count': 0,
                'processing_time_ms': 0,
                'method': 'mediapipe',
                'error': str(e)
            }

    def draw_faces(self, image: np.ndarray, detections: List[Dict],
                   box_color: tuple = (0, 255, 0),
                   thickness: int = 2) -> np.ndarray:
        """Draw face bounding boxes on image"""
        output = image.copy()

        for face in detections:
            x, y, w, h = face['x'], face['y'], face['width'], face['height']
            conf = face['confidence']

            # Draw rectangle
            cv2.rectangle(output, (x, y), (x + w, y + h), box_color, thickness)

            # Draw label
            label = f"Face {conf:.0%}"
            cv2.putText(output, label, (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

        return output


class YOLOv8FaceDetector:
    """
    Face Detection using YOLOv8 Face model
    State-of-the-art accuracy with ONNX runtime
    """

    def __init__(self):
        self.model = None
        self.session = None
        self.available = False
        self.confidence_threshold = 0.5
        self.iou_threshold = 0.45
        self._init_yolov8()

    def _init_yolov8(self):
        """Initialize YOLOv8 Face detection model"""
        try:
            model_path = self._get_model_path()

            if model_path and os.path.exists(model_path):
                # Try ONNX Runtime first
                try:
                    import onnxruntime as ort
                    self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
                    self.available = True
                    print(f"[YOLOv8] Model loaded with ONNX Runtime: {model_path}")
                    return
                except ImportError:
                    pass

                # Fallback to OpenCV DNN
                try:
                    self.model = cv2.dnn.readNetFromONNX(model_path)
                    self.available = True
                    print(f"[YOLOv8] Model loaded with OpenCV DNN: {model_path}")
                    return
                except Exception as e:
                    print(f"[YOLOv8] OpenCV DNN failed: {e}")

            # Model not found - provide instructions
            print("[YOLOv8] Model not found. To enable YOLOv8 detection:")
            print("[YOLOv8] 1. Download yolov8n.onnx from:")
            print("[YOLOv8]    https://github.com/LaFeuilleRouge/yolov8-face.onnx/releases")
            print("[YOLOv8] 2. Save it to: backend/models/yolov8n.onnx")
            print("[YOLOv8] 3. Restart the server")
            print("[YOLOv8] Current status: Using Haar Cascade fallback")

        except Exception as e:
            print(f"[YOLOv8] Initialization failed: {e}")
            self.available = False

    def _get_model_path(self) -> Optional[str]:
        """Get path to YOLOv8 face model"""
        possible_paths = [
            os.path.join(os.path.dirname(__file__), 'yolov8n.onnx'),
            os.path.join(os.path.dirname(__file__), 'yolov8n_face.onnx'),
            os.path.join(os.path.dirname(__file__), 'face_detection_yolov8m.onnx'),
            os.path.join(os.path.dirname(__file__), 'models', 'yolov8n.onnx'),
        ]
        for path in possible_paths:
            if os.path.exists(path):
                return path
        return None

    def _download_model(self):
        """Download YOLOv8 face detection model"""
        try:
            import urllib.request

            # Model URL (yolov8n-face from huggingface)
            model_url = "https://huggingface.co/Asymmetricfinity/face-detection-yolov8n/resolve/main/yolov8n.onnx"

            model_dir = os.path.dirname(__file__)
            model_path = os.path.join(model_dir, 'yolov8n.onnx')

            if os.path.exists(model_path):
                print(f"[YOLOv8] Model already exists: {model_path}")
                return

            print("[YOLOv8] Downloading YOLOv8n face detection model...")
            print("[YOLOv8] This may take a few minutes...")

            # Download with progress
            def report_progress(block_num, block_size, total_size):
                downloaded = block_num * block_size
                percent = min(100, downloaded * 100 / total_size)
                print(f"\r[YOLOv8] Downloaded: {percent:.1f}%", end='', flush=True)

            urllib.request.urlretrieve(model_url, model_path, reporthook=report_progress)
            print(f"\n[YOLOv8] Model downloaded: {model_path}")

        except Exception as e:
            print(f"[YOLOv8] Download failed: {e}")
            print("[YOLOv8] You can manually download from:")
            print("[YOLOv8] https://huggingface.co/Asymmetricfinity/face-detection-yolov8n")

    def _preprocess(self, image: np.ndarray):
        """Preprocess image for YOLOv8"""
        # Resize to model input size (640x640 for yolov8n)
        input_size = 640
        resized = cv2.resize(image, (input_size, input_size))

        # Normalize
        blob = cv2.dnn.blobFromImage(resized, 1/255.0, (input_size, input_size),
                                     swapRB=True, crop=False)

        return blob, resized

    def _postprocess(self, outputs, orig_shape, processed_shape):
        """Postprocess YOLOv8 outputs"""
        results = []

        # Get original image dimensions
        orig_h, orig_w = orig_shape[:2]
        proc_h, proc_w = processed_shape[:2]

        # YOLOv8 output shape: [1, 84, 8400] or similar
        # 84 = 4 (box) + 1 (conf) + 79 (classes)
        if len(outputs) > 0:
            output = outputs[0]

            if output.shape[0] == 84:
                # Transpose: [84, 8400] -> [8400, 84]
                output = output.T

                # Extract boxes and confidence
                boxes = output[:, :4]
                confidences = output[:, 4]

                # Find boxes above threshold
                mask = confidences > self.confidence_threshold

                if mask.any():
                    boxes = boxes[mask]
                    confidences = confidences[mask]

                    for box, conf in zip(boxes, confidences):
                        # Convert from xywh to xyxy
                        x, y, w, h = box
                        x1 = int((x - w/2) * orig_w / proc_w)
                        y1 = int((y - h/2) * orig_h / proc_h)
                        x2 = int((x + w/2) * orig_w / proc_w)
                        y2 = int((y + h/2) * orig_h / proc_h)

                        results.append({
                            'x': max(0, x1),
                            'y': max(0, y1),
                            'width': x2 - x1,
                            'height': y2 - y1,
                            'confidence': float(conf),
                            'center_x': int((x1 + x2) // 2),
                            'center_y': int((y1 + y2) // 2)
                        })

        return results

    def detect(self, image: np.ndarray) -> Dict:
        """
        Detect faces using YOLOv8

        Args:
            image: BGR image from OpenCV

        Returns:
            Dictionary with faces, count, and processing time
        """
        start_time = time.time()

        if not self.available:
            return {
                'faces': [],
                'count': 0,
                'processing_time_ms': 0,
                'method': 'yolov8',
                'error': 'YOLOv8 model not available'
            }

        try:
            # Preprocess
            blob, resized = self._preprocess(image)
            orig_shape = image.shape

            if self.session:
                # Use ONNX Runtime
                input_name = self.session.get_inputs()[0].name
                outputs = self.session.run(None, {input_name: blob})
            else:
                # Use OpenCV DNN
                self.model.setInput(blob)
                outputs = self.model.forward()

            # Postprocess
            faces = self._postprocess(outputs, orig_shape, resized.shape)

            processing_time = (time.time() - start_time) * 1000

            return {
                'faces': faces,
                'count': len(faces),
                'processing_time_ms': round(processing_time, 2),
                'method': 'yolov8'
            }

        except Exception as e:
            print(f"[YOLOv8] Detection error: {e}")
            return {
                'faces': [],
                'count': 0,
                'processing_time_ms': 0,
                'method': 'yolov8',
                'error': str(e)
            }

    def draw_faces(self, image: np.ndarray, detections: List[Dict],
                   box_color: tuple = (0, 255, 0),
                   thickness: int = 2) -> np.ndarray:
        """Draw face bounding boxes on image"""
        output = image.copy()

        for face in detections:
            x, y, w, h = face['x'], face['y'], face['width'], face['height']
            conf = face['confidence']

            # Draw rectangle
            cv2.rectangle(output, (x, y), (x + w, y + h), box_color, thickness)

            # Draw label
            label = f"YOLOv8 {conf:.0%}"
            cv2.putText(output, label, (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

        return output


class RetinaFaceDetector:
    """
    Face Detection using RetinaFace (MXNet-based)
    Very accurate for various face sizes and conditions
    """

    def __init__(self):
        self.model = None
        self.available = False
        self._init_retinaface()

    def _init_retinaface(self):
        """Initialize RetinaFace model"""
        try:
            # Try to import mxnet or use OpenCV DNN version
            model_path = self._get_model_path()

            if model_path and os.path.exists(model_path):
                try:
                    self.model = cv2.dnn.readNetFromONNX(model_path)
                    self.available = True
                    print(f"[RetinaFace] Model loaded: {model_path}")
                    return
                except Exception as e:
                    print(f"[RetinaFace] Failed to load model: {e}")

            print("[RetinaFace] Model not available. Install face-detection model for better accuracy.")

        except Exception as e:
            print(f"[RetinaFace] Initialization failed: {e}")
            self.available = False

    def _get_model_path(self) -> Optional[str]:
        """Get path to RetinaFace model"""
        possible_paths = [
            os.path.join(os.path.dirname(__file__), 'retinaface.onnx'),
            os.path.join(os.path.dirname(__file__), ' RetinaFace_resnet50.onnx'),
        ]
        for path in possible_paths:
            if os.path.exists(path):
                return path
        return None

    def detect(self, image: np.ndarray) -> Dict:
        """Detect faces using RetinaFace"""
        start_time = time.time()

        if not self.available:
            return {
                'faces': [],
                'count': 0,
                'processing_time_ms': 0,
                'method': 'retinaface',
                'error': 'RetinaFace model not available'
            }

        try:
            # Preprocess
            input_size = 640
            resized = cv2.resize(image, (input_size, input_size))
            blob = cv2.dnn.blobFromImage(resized, 1/255.0, (input_size, input_size),
                                         swapRB=True, crop=False)

            # Forward pass
            self.model.setInput(blob)
            outputs = self.model.forward()

            # Postprocess (simplified)
            faces = []
            h, w = image.shape[:2]

            # Parse outputs based on model format
            # This is simplified - actual implementation depends on model version
            if outputs is not None and len(outputs) > 0:
                for i in range(min(100, outputs.shape[2])):
                    conf = outputs[0, 0, i, 0]
                    if conf > 0.5:
                        x1 = int(outputs[0, 0, i, 1] * w)
                        y1 = int(outputs[0, 0, i, 2] * h)
                        x2 = int(outputs[0, 0, i, 3] * w)
                        y2 = int(outputs[0, 0, i, 4] * h)

                        faces.append({
                            'x': max(0, x1),
                            'y': max(0, y1),
                            'width': x2 - x1,
                            'height': y2 - y1,
                            'confidence': float(conf),
                            'center_x': int((x1 + x2) // 2),
                            'center_y': int((y1 + y2) // 2)
                        })

            processing_time = (time.time() - start_time) * 1000

            return {
                'faces': faces,
                'count': len(faces),
                'processing_time_ms': round(processing_time, 2),
                'method': 'retinaface'
            }

        except Exception as e:
            print(f"[RetinaFace] Detection error: {e}")
            return {
                'faces': [],
                'count': 0,
                'processing_time_ms': 0,
                'method': 'retinaface',
                'error': str(e)
            }


def get_all_detectors():
    """Get all available DNN detectors"""
    detectors = {
        'mediapipe': MediaPipeFaceDetector(),
        'yolov8': YOLOv8FaceDetector(),
        'retinaface': RetinaFaceDetector(),
    }
    return detectors
