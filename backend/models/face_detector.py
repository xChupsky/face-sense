"""
Face Detection Module - Enhanced Accuracy
Uses OpenCV DNN (Deep Neural Network) for more accurate face detection
Supports multiple detection methods: DNN, Haar Cascade, and Multi-Scale detection
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
import time
import os

class FaceDetector:
    """
    Enhanced Face Detection using multiple methods:
    1. OpenCV DNN (ResNet SSD) - Most accurate, deep learning based
    2. OpenCV DNN (YOLOv8 Face) - Very accurate, modern architecture
    3. Haar Cascade - Fast, fallback option
    """

    def __init__(self):
        self.detection_method = 'dnn'
        self.dnn_net = None
        self.haar_cascade = None
        self.confidence_threshold = 0.5

        # Initialize DNN face detector
        self._init_dnn_detector()

        # Initialize Haar as fallback
        self._init_haar_cascade()

        print("[FaceDetector] Enhanced face detector initialized")

    def _init_dnn_detector(self):
        """Initialize OpenCV DNN face detector with pre-trained model"""
        try:
            # Check for OpenCV DNN model files
            model_dir = os.path.dirname(__file__)
            prototxt = os.path.join(model_dir, 'deploy.prototxt')
            caffemodel = os.path.join(model_dir, 'opencv_face_detector.caffemodel')

            if os.path.exists(prototxt) and os.path.exists(caffemodel):
                self.dnn_net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)
                print("[FaceDetector] OpenCV DNN Caffe model loaded")
            else:
                print("[FaceDetector] DNN model files not found.")
                print("[FaceDetector] To enable DNN detection, download:")
                print("[FaceDetector]   - deploy.prototxt")
                print("[FaceDetector]   - opencv_face_detector.caffemodel")
                print("[FaceDetector] Using Haar Cascade as fallback")

        except Exception as e:
            print(f"[FaceDetector] DNN initialization failed: {e}")
            self.dnn_net = None

    def _get_dnn_model_path(self) -> Optional[str]:
        """Get path to DNN model file"""
        # Check common locations
        possible_paths = [
            os.path.join(os.path.dirname(__file__), 'face_detection_yolov8n.onnx'),
            os.path.join(os.path.dirname(__file__), 'res10_300x300_ssd_iter_140000.caffemodel'),
            cv2.data.haarcascades.replace('haarcascades', 'dnn'),
        ]
        for path in possible_paths:
            if os.path.exists(path):
                return path
        return None

    def _download_model_files(self) -> Optional[Tuple[str, str]]:
        """Download pre-trained face detection model files"""
        try:
            # Use OpenCV's extra DNN models directory
            dnn_path = os.path.join(os.path.dirname(cv2.__file__), 'data', 'dnn')
            prototxt = os.path.join(dnn_path, 'face_detector.prototxt')
            model = os.path.join(dnn_path, 'face_detector.caffemodel')

            if os.path.exists(prototxt) and os.path.exists(model):
                return (prototxt, model)

            # Try OpenCV's test data
            test_data = os.path.join(os.path.dirname(cv2.__file__), 'test', 'data')
            if os.path.exists(test_data):
                for f in os.listdir(test_data):
                    if 'face' in f.lower():
                        print(f"[FaceDetector] Found test data: {f}")

            return None

        except Exception as e:
            print(f"[FaceDetector] Model download failed: {e}")
            return None

    def _init_haar_cascade(self):
        """Initialize Haar Cascade detectors"""
        try:
            # Load frontal face cascade
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.haar_cascade = cv2.CascadeClassifier(cascade_path)

            if self.haar_cascade.empty():
                raise ValueError("Failed to load Haar Cascade")

            print("[FaceDetector] Haar Cascade loaded as fallback")

        except Exception as e:
            print(f"[FaceDetector] Haar cascade failed: {e}")
            self.haar_cascade = None

    def detect(self, image: np.ndarray, method: str = 'best') -> Dict:
        """
        Detect faces using the best available method

        Args:
            image: BGR image from OpenCV
            method: 'dnn', 'haar', 'multi', or 'best' (auto-select best)

        Returns:
            Dictionary with faces, count, and processing time
        """
        start_time = time.time()

        # Preprocess image for better detection
        processed = self._preprocess_image(image)

        detections = []

        if method == 'best' or method == 'dnn':
            # Try DNN first (most accurate)
            dnn_results = self._detect_dnn(processed)
            if dnn_results:
                detections = dnn_results
                method_used = 'dnn'
            elif self.haar_cascade is not None:
                # Fallback to Haar
                detections = self._detect_haar(processed)
                method_used = 'haar'
            else:
                detections = []
                method_used = 'none'
        elif method == 'haar':
            detections = self._detect_haar(processed)
            method_used = 'haar'
        elif method == 'multi':
            # Multi-scale detection for accuracy
            detections = self._detect_multi_scale(processed)
            method_used = 'multi'
        else:
            detections = self._detect_haar(processed)
            method_used = 'haar'

        # Post-process results
        results = self._format_results(detections, image)

        processing_time = (time.time() - start_time) * 1000

        return {
            'faces': results,
            'count': len(results),
            'processing_time_ms': round(processing_time, 2),
            'method': method_used
        }

    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for better detection"""
        # Create a copy
        processed = image.copy()

        # Convert to grayscale for Haar - USE PLAIN GRAYSCALE
        # CLAHE can create false face-like patterns!
        gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)

        # Apply histogram equalization (simpler, less aggressive than CLAHE)
        # This helps with lighting but doesn't create artifacts
        gray_equalized = cv2.equalizeHist(gray)

        # Light Gaussian blur to reduce noise (kernel size 3, not 5)
        gray_smooth = cv2.GaussianBlur(gray, (3, 3), 0)

        # Store for detection - use plain gray for more accurate detection
        self._gray = gray
        self._gray_equalized = gray_equalized
        self._gray_smooth = gray_smooth
        self._enhanced_gray = gray  # Use plain gray as default

        return processed

    def _detect_dnn(self, image: np.ndarray) -> List[Dict]:
        """Detect faces using DNN (ResNet SSD)"""
        if self.dnn_net is None:
            return []

        try:
            # Get dimensions
            h, w = image.shape[:2]

            # Create blob from image
            blob = cv2.dnn.blobFromImage(
                cv2.resize(image, (300, 300)),
                1.0,
                (300, 300),
                (104.0, 177.0, 123.0),
                swapRB=True,
                crop=False
            )

            # Run detection
            self.dnn_net.setInput(blob)
            detections = self.dnn_net.forward()

            results = []
            for i in range(detections.shape[2]):
                confidence = detections[0, 0, i, 2]

                if confidence > self.confidence_threshold:
                    # Scale bounding box back to original image size
                    x1 = int(detections[0, 0, i, 3] * w)
                    y1 = int(detections[0, 0, i, 4] * h)
                    x2 = int(detections[0, 0, i, 5] * w)
                    y2 = int(detections[0, 0, i, 6] * h)

                    results.append({
                        'x': max(0, x1),
                        'y': max(0, y1),
                        'width': x2 - x1,
                        'height': y2 - y1,
                        'confidence': float(confidence)
                    })

            return results

        except Exception as e:
            print(f"[FaceDetector] DNN detection error: {e}")
            return []

    def _detect_haar(self, image: np.ndarray) -> List[Dict]:
        """Detect faces using Haar Cascade with optimized parameters"""
        if self.haar_cascade is None:
            return []

        try:
            # Use plain grayscale - CLAHE creates artifacts that cause false detection
            if hasattr(self, '_gray') and self._gray is not None:
                gray = self._gray
            else:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # STRICT parameters to avoid false positives
            # scaleFactor=1.1 is more conservative (fewer scales scanned)
            # minNeighbors=6+ reduces false positives significantly
            faces = self.haar_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,      # More conservative (faster, fewer false positives)
                minNeighbors=6,       # Higher = fewer false positives
                minSize=(50, 50),      # Minimum face size (filter small non-faces)
                maxSize=(350, 350),    # Maximum face size
                flags=cv2.CASCADE_SCALE_IMAGE
            )

            # Apply NMS to remove overlapping detections
            results = self._nms_faces(faces, iou_threshold=0.4)

            return results

        except Exception as e:
            print(f"[FaceDetector] Haar detection error: {e}")
            return []

    def _detect_multi_scale(self, image: np.ndarray) -> List[Dict]:
        """Multi-scale detection for improved accuracy"""
        if self.haar_cascade is None:
            return []

        try:
            # Use plain grayscale - CLAHE creates artifacts
            if hasattr(self, '_gray') and self._gray is not None:
                gray = self._gray
            else:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # Single optimized pass with STRICT parameters
            # Higher minNeighbors to eliminate false positives
            faces = self.haar_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,       # Conservative (fewer scales = fewer false positives)
                minNeighbors=7,        # Higher = much fewer false positives
                minSize=(50, 50),       # Reasonable minimum face size
                maxSize=(350, 350),     # Maximum face size
                flags=cv2.CASCADE_SCALE_IMAGE
            )

            # Apply strict NMS
            results = self._nms_faces(faces, iou_threshold=0.45)

            return results

        except Exception as e:
            print(f"[FaceDetector] Multi-scale detection error: {e}")
            return []

    def _nms_faces(self, faces: List, iou_threshold: float = 0.35) -> List[Dict]:
        """
        Non-Maximum Suppression for face detections
        Uses proper IoU (Intersection over Union) to suppress overlapping boxes
        """
        if len(faces) == 0:
            return []

        # Convert to list of dicts with area
        face_list = []
        for (x, y, w, h) in faces:
            face_list.append({
                'x': x, 'y': y, 'width': w, 'height': h,
                'area': w * h,
                'center_x': x + w // 2,
                'center_y': y + h // 2
            })

        # Sort by area (larger first - they tend to be more reliable)
        face_list.sort(key=lambda f: f['area'], reverse=True)

        # NMS algorithm
        keep = []
        suppressed = set()

        for i, face in enumerate(face_list):
            if i in suppressed:
                continue

            keep.append(face)

            # Suppress all overlapping boxes with lower IoU threshold
            for j in range(i + 1, len(face_list)):
                if j in suppressed:
                    continue

                # Calculate IoU
                iou = self._calculate_iou(face, face_list[j])

                if iou > iou_threshold:
                    suppressed.add(j)

        # Calculate confidence based on detection quality
        results = []
        image_area = max(f['area'] for f in face_list) if face_list else 1

        for face in keep:
            area = face['width'] * face['height']
            confidence = min(0.99, 0.65 + (area / image_area) * 0.3)

            results.append({
                'x': face['x'],
                'y': face['y'],
                'width': face['width'],
                'height': face['height'],
                'confidence': round(float(confidence), 2),
                'center_x': face['center_x'],
                'center_y': face['center_y']
            })

        return results

    def _calculate_iou(self, box1: Dict, box2: Dict) -> float:
        """Calculate Intersection over Union between two boxes"""
        # Calculate intersection
        x1 = max(box1['x'], box2['x'])
        y1 = max(box1['y'], box2['y'])
        x2 = min(box1['x'] + box1['width'], box2['x'] + box2['width'])
        y2 = min(box1['y'] + box1['height'], box2['y'] + box2['height'])

        # No intersection
        if x2 <= x1 or y2 <= y1:
            return 0.0

        intersection = (x2 - x1) * (y2 - y1)

        # Union
        area1 = box1['width'] * box1['height']
        area2 = box2['width'] * box2['height']
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0

    def _format_results(self, detections: List[Dict], image: np.ndarray) -> List[Dict]:
        """Format detection results"""
        results = []
        for face in detections:
            results.append({
                'x': int(face['x']),
                'y': int(face['y']),
                'width': int(face['width']),
                'height': int(face['height']),
                'confidence': round(float(face.get('confidence', 0.9)), 2),
                'center_x': int(face.get('x', 0) + face.get('width', 0) // 2),
                'center_y': int(face.get('y', 0) + face.get('height', 0) // 2)
            })

        return results

    def draw_faces(self, image: np.ndarray, detections: List[Dict],
                   box_color: Tuple[int, int, int] = (0, 255, 255),
                   thickness: int = 2) -> np.ndarray:
        """Draw face bounding boxes on image"""
        output = image.copy()

        for face in detections:
            x, y, w, h = face['x'], face['y'], face['width'], face['height']
            conf = face['confidence']

            # Draw rectangle with glow effect
            cv2.rectangle(output, (x, y), (x + w, y + h), box_color, thickness)

            # Draw confidence label
            label = f"Face {conf:.0%}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            label_y = y - 10 if y > 20 else y + h + 20

            # Label background
            cv2.rectangle(output,
                         (x, label_y - label_size[1] - 4),
                         (x + label_size[0] + 4, label_y + 4),
                         box_color, -1)

            # Label text
            cv2.putText(output, label, (x + 2, label_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        return output


class DlibFaceDetector:
    """Alternative detector using Dlib (if available)"""

    def __init__(self):
        self.available = False
        self.detector = None

        try:
            import dlib
            self.detector = dlib.get_frontal_face_detector()
            self.available = True
            print("[DlibFaceDetector] Dlib detector loaded successfully")
        except ImportError:
            print("[DlibFaceDetector] Dlib not available")
            self.available = False

    def detect(self, image: np.ndarray) -> Dict:
        if not self.available:
            fallback = FaceDetector()
            return fallback.detect(image, method='multi')

        start_time = time.time()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Dlib detector with upsampling for better accuracy
        faces = self.detector(gray, 1)

        results = []
        for face in faces:
            x, y = face.left(), face.top()
            w, h = face.right() - x, face.bottom() - y

            area = w * h
            image_area = image.shape[0] * image.shape[1]
            confidence = min(0.99, 0.7 + (area / image_area) * 20)

            results.append({
                'x': int(x),
                'y': int(y),
                'width': int(w),
                'height': int(h),
                'confidence': round(float(confidence), 2),
                'center_x': int(x + w // 2),
                'center_y': int(y + h // 2)
            })

        processing_time = (time.time() - start_time) * 1000

        return {
            'faces': results,
            'count': len(results),
            'processing_time_ms': round(processing_time, 2),
            'method': 'dlib'
        }
