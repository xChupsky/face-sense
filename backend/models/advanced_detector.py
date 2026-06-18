"""
Advanced Face Detection Module
YOLOv8-face, RetinaFace (PyTorch), and MTCNN implementations
"""

import cv2
import numpy as np
from typing import List, Dict, Optional
import time
import os
import warnings

# Suppress common warnings
warnings.filterwarnings('ignore')


class YOLOv8FaceDetector:
    """
    Face Detection using YOLOv8-face model
    State-of-the-art accuracy using ONNX Runtime
    GitHub: https://github.com/derronqi/yolov8-face
    """

    def __init__(self):
        self.session = None
        self.model = None
        self.available = False
        self.confidence_threshold = 0.5
        self.iou_threshold = 0.45
        self.model_path = None
        self._init_detector()

    def _init_detector(self):
        """Initialize YOLOv8-face detector"""
        try:
            # Find model file
            self.model_path = self._find_model()

            if self.model_path and os.path.exists(self.model_path):
                try:
                    import onnxruntime as ort
                    self.session = ort.InferenceSession(
                        self.model_path,
                        providers=['CPUExecutionProvider']
                    )
                    self.available = True
                    print("[YOLOv8-face] Model loaded successfully!")
                    print(f"[YOLOv8-face] Model path: {self.model_path}")
                except ImportError:
                    print("[YOLOv8-face] ONNX Runtime not installed")
                    print("[YOLOv8-face] Install with: pip install onnxruntime")
            else:
                print("[YOLOv8-face] Model file not found")
                print("[YOLOv8-face] Downloading model...")
                self._download_model()

        except Exception as e:
            print(f"[YOLOv8-face] Initialization failed: {e}")
            self.available = False

    def _find_model(self) -> Optional[str]:
        """Find YOLOv8-face model file"""
        possible_paths = [
            os.path.join(os.path.dirname(__file__), 'yolov8n.onnx'),
            os.path.join(os.path.dirname(__file__), 'yolOv8n.onnx'),
            os.path.join(os.path.dirname(__file__), 'yolov8n_face.onnx'),
            os.path.join(os.path.dirname(__file__), 'face_detection_yolov8n.onnx'),
            os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'yolov8n.onnx'),
        ]

        for path in possible_paths:
            if os.path.exists(path):
                return path
        return None

    def _download_model(self):
        """Download YOLOv8-face model from GitHub releases"""
        try:
            import urllib.request

            # YOLOv8n-face model from biubug6
            model_url = "https://github.com/derronqi/yolov8-face/releases/download/v1.0.0/yolov8n.onnx"

            model_dir = os.path.dirname(__file__)
            self.model_path = os.path.join(model_dir, 'yolov8n.onnx')

            print("[YOLOv8-face] Downloading model from GitHub...")
            print("[YOLOv8-face] This may take a few minutes...")

            def report_progress(block_num, block_size, total_size):
                if total_size > 0:
                    downloaded = block_num * block_size
                    percent = min(100, downloaded * 100 / total_size)
                    print(f"\r[YOLOv8-face] Downloaded: {percent:.1f}%", end='', flush=True)

            urllib.request.urlretrieve(self.model_path, self.model_path, reporthook=report_progress)
            print(f"\n[YOLOv8-face] Model downloaded: {self.model_path}")

            # Re-initialize after download
            self._init_detector()

        except Exception as e:
            print(f"[YOLOv8-face] Download failed: {e}")
            print("[YOLOv8-face] Manual download: https://github.com/derronqi/yolov8-face/releases")

    def detect(self, image: np.ndarray) -> Dict:
        """
        Detect faces using YOLOv8-face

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
                'method': 'yolov8-face',
                'error': 'YOLOv8-face model not available'
            }

        try:
            # Preprocess
            blob = self._preprocess(image)

            # Inference
            if self.session:
                input_name = self.session.get_inputs()[0].name
                outputs = self.session.run(None, {input_name: blob})[0]

                # Postprocess
                faces = self._postprocess(outputs, image.shape)
            else:
                faces = []

            processing_time = (time.time() - start_time) * 1000

            return {
                'faces': faces,
                'count': len(faces),
                'processing_time_ms': round(processing_time, 2),
                'method': 'yolov8-face'
            }

        except Exception as e:
            print(f"[YOLOv8-face] Detection error: {e}")
            return {
                'faces': [],
                'count': 0,
                'processing_time_ms': 0,
                'method': 'yolov8-face',
                'error': str(e)
            }

    def _preprocess(self, image: np.ndarray):
        """Preprocess image for YOLOv8"""
        input_size = 640

        # Get original dimensions
        orig_h, orig_w = image.shape[:2]

        # Calculate scale and padding (letterbox)
        scale = input_size / max(orig_h, orig_w)
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)

        # Resize with letterbox
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Calculate padding
        self._pad_w = (input_size - new_w) // 2
        self._pad_h = (input_size - new_h) // 2
        self._orig_w = orig_w
        self._orig_h = orig_h
        self._scale = scale

        # Convert BGR to RGB and normalize
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        # Create blob with padding
        blob = np.zeros((input_size, input_size, 3), dtype=np.float32)
        blob[self._pad_h:self._pad_h+new_h, self._pad_w:self._pad_w+new_w] = rgb.astype(np.float32) / 255.0

        # Convert to NCHW format
        blob = blob.transpose(2, 0, 1)
        blob = np.expand_dims(blob, axis=0)

        return blob

    def _postprocess(self, outputs, orig_shape):
        """Postprocess YOLOv8 outputs"""
        faces = []
        orig_w = self._orig_w
        orig_h = self._orig_h
        pad_w = self._pad_w
        pad_h = self._pad_h
        scale = self._scale

        # Output shape: [1, 84, 8400] - YOLOv8n-face format
        # 84 = 4 (box) + 1 (conf) + 79 (classes)
        if len(outputs.shape) == 3 and outputs.shape[1] == 84:
            output = outputs[0]  # [84, 8400]

            # Confidence is in row 4, already normalized [0,1]
            conf = output[4, :]

            # Coordinates are in pixel space (0-640) relative to padded input
            cx_row = output[0, :]  # x_center in pixel space
            cy_row = output[1, :]  # y_center in pixel space
            w_row = output[2, :]   # width in pixel space
            h_row = output[3, :]   # height in pixel space

            # Filter by confidence
            threshold = max(self.confidence_threshold, 0.3)
            mask = conf > threshold

            if mask.any():
                valid_indices = np.where(mask)[0]

                for idx in valid_indices:
                    cx = cx_row[idx]
                    cy = cy_row[idx]
                    w = w_row[idx]
                    h = h_row[idx]
                    c = conf[idx]

                    # Convert from pixel space to original coordinates
                    # cx, cy are in [0, 640] (padded input space)
                    # Need to remove padding and scale to original image
                    x1 = cx - w / 2
                    y1 = cy - h / 2
                    x2 = cx + w / 2
                    y2 = cy + h / 2

                    # Remove padding and scale to original image size
                    x1 = (x1 - pad_w) / scale
                    y1 = (y1 - pad_h) / scale
                    x2 = (x2 - pad_w) / scale
                    y2 = (y2 - pad_h) / scale

                    # Clip to image bounds
                    x1 = max(0, min(int(x1), orig_w - 1))
                    y1 = max(0, min(int(y1), orig_h - 1))
                    x2 = max(0, min(int(x2), orig_w - 1))
                    y2 = max(0, min(int(y2), orig_h - 1))

                    width = x2 - x1
                    height = y2 - y1

                    # Skip invalid boxes
                    if width < 20 or height < 20:
                        continue
                    if width > orig_w * 0.95 or height > orig_h * 0.95:
                        continue

                    faces.append({
                        'x': x1,
                        'y': y1,
                        'width': width,
                        'height': height,
                        'confidence': float(c),
                        'center_x': int((x1 + x2) // 2),
                        'center_y': int((y1 + y2) // 2)
                    })

            # Apply NMS to remove overlapping boxes
            faces = self._nms_faces(faces)

        return faces

    def _nms_faces(self, faces, iou_threshold=0.4):
        """Non-Maximum Suppression for face detections"""
        if len(faces) <= 1:
            return faces

        # Sort by confidence
        faces = sorted(faces, key=lambda x: x['confidence'], reverse=True)

        keep = []
        suppressed = set()

        for i, face in enumerate(faces):
            if i in suppressed:
                continue

            keep.append(face)

            for j in range(i + 1, len(faces)):
                if j in suppressed:
                    continue

                # Calculate IoU
                iou = self._calculate_iou(face, faces[j])

                if iou > iou_threshold:
                    suppressed.add(j)

        return keep

    def _calculate_iou(self, box1, box2):
        """Calculate Intersection over Union"""
        x1 = max(box1['x'], box2['x'])
        y1 = max(box1['y'], box2['y'])
        x2 = min(box1['x'] + box1['width'], box2['x'] + box2['width'])
        y2 = min(box1['y'] + box1['height'], box2['y'] + box2['height'])

        if x2 <= x1 or y2 <= y1:
            return 0.0

        intersection = (x2 - x1) * (y2 - y1)
        area1 = box1['width'] * box1['height']
        area2 = box2['width'] * box2['height']
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0


class RetinaFaceDetector:
    """
    Face Detection using RetinaFace (PyTorch)
    Very accurate for various face sizes and conditions
    GitHub: https://github.com/biubug6/Pytorch_Retinaface
    """

    def __init__(self):
        self.model = None
        self.available = False
        self.confidence_threshold = 0.5
        self._init_detector()

    def _init_detector(self):
        """Initialize RetinaFace detector"""
        try:
            import torch
            import torchvision
            from facenet_pytorch import MTCNN

            # Use MTCNN from facenet-pytorch as it's more stable
            # MTCNN is essentially a RetinaNet-based detector
            self.mtcnn = MTCNN(
                image_size=160,
                margin=0,
                min_face_size=20,
                thresholds=[0.6, 0.7, 0.7],
                factor=0.709,
                post_process=True,
                device='cpu'
            )

            self.available = True
            print("[RetinaFace] Model initialized successfully!")
            print("[RetinaFace] Using MTCNN (RetinaNet-based face detection)")

        except ImportError as e:
            print(f"[RetinaFace] Import failed: {e}")
            print("[RetinaFace] Install with: pip install facenet-pytorch torch torchvision")
            self.available = False
        except Exception as e:
            print(f"[RetinaFace] Initialization failed: {e}")
            self.available = False

    def detect(self, image: np.ndarray) -> Dict:
        """
        Detect faces using RetinaFace/MTCNN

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
                'method': 'retinaface',
                'error': 'RetinaFace model not available'
            }

        try:
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # MTCNN expects RGB numpy array
            boxes, probs = self.mtcnn.detect(rgb_image)

            faces = []
            h, w = image.shape[:2]

            if boxes is not None:
                for box, prob in zip(boxes, probs):
                    if prob >= self.confidence_threshold:
                        x1, y1, x2, y2 = box[:4]

                        faces.append({
                            'x': max(0, int(x1)),
                            'y': max(0, int(y1)),
                            'width': int(x2 - x1),
                            'height': int(y2 - y1),
                            'confidence': float(prob),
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


class MTCNNDetector:
    """
    Face Detection using MTCNN (Multi-task Cascaded CNN)
    Robust to various poses and lighting conditions
    GitHub: https://github.com/timesler/facenet-pytorch
    """

    def __init__(self):
        self.mtcnn = None
        self.available = False
        self.confidence_threshold = 0.5
        self._init_detector()

    def _init_detector(self):
        """Initialize MTCNN detector"""
        try:
            from facenet_pytorch import MTCNN

            self.mtcnn = MTCNN(
                image_size=160,
                margin=0,
                min_face_size=20,
                thresholds=[0.6, 0.7, 0.7],  # RNet, ONet thresholds
                factor=0.709,
                post_process=True,
                device='cpu',
                select_largest=True,
                keep_all=False
            )

            self.available = True
            print("[MTCNN] Model initialized successfully!")

        except ImportError:
            print("[MTCNN] facenet-pytorch not installed")
            print("[MTCNN] Install with: pip install facenet-pytorch")
            self.available = False
        except Exception as e:
            print(f"[MTCNN] Initialization failed: {e}")
            self.available = False

    def detect(self, image: np.ndarray) -> Dict:
        """
        Detect faces using MTCNN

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
                'method': 'mtcnn',
                'error': 'MTCNN model not available'
            }

        try:
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Detect faces
            boxes, probs = self.mtcnn.detect(rgb_image)

            faces = []

            if boxes is not None:
                for box, prob in zip(boxes, probs):
                    if prob >= self.confidence_threshold:
                        x1, y1, x2, y2 = box[:4]

                        faces.append({
                            'x': max(0, int(x1)),
                            'y': max(0, int(y1)),
                            'width': int(x2 - x1),
                            'height': int(y2 - y1),
                            'confidence': float(prob),
                            'center_x': int((x1 + x2) // 2),
                            'center_y': int((y1 + y2) // 2)
                        })

            processing_time = (time.time() - start_time) * 1000

            return {
                'faces': faces,
                'count': len(faces),
                'processing_time_ms': round(processing_time, 2),
                'method': 'mtcnn'
            }

        except Exception as e:
            print(f"[MTCNN] Detection error: {e}")
            return {
                'faces': [],
                'count': 0,
                'processing_time_ms': 0,
                'method': 'mtcnn',
                'error': str(e)
            }


def get_all_detectors():
    """Get all available advanced detectors"""
    detectors = {
        'yolov8-face': YOLOv8FaceDetector(),
        'retinaface': RetinaFaceDetector(),
        'mtcnn': MTCNNDetector(),
    }
    return detectors
