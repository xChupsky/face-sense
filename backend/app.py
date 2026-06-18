"""
Face Sense - Real-Time Face Detection API
"""

import base64
import io
import time
import os
import urllib.request
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from PIL import Image
import cv2
import numpy as np

from models.face_detector import FaceDetector
from models.advanced_detector import YOLOv8FaceDetector

# Serve frontend from static directory
app = Flask(__name__, static_folder='static', static_url_path='')
CORS(app)

# Initialize face detectors
face_detector = FaceDetector()  # Fallback: OpenCV DNN + Haar
yolov8_detector = YOLOv8FaceDetector()

# Optional: MTCNN/RetinaFace (if facenet-pytorch installed)
try:
    from models.advanced_detector import RetinaFaceDetector, MTCNNDetector
    retinaface_detector = RetinaFaceDetector()
    mtcnn_detector = MTCNNDetector()
    OPTIONAL_DETECTORS_AVAILABLE = True
except (ImportError, Exception) as e:
    print(f"[Face Sense] Optional detectors not available: {e}")
    retinaface_detector = None
    mtcnn_detector = None
    OPTIONAL_DETECTORS_AVAILABLE = False

# Statistics
stats = {
    'total_requests': 0,
    'total_faces_detected': 0,
    'uptime_start': time.time()
}


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'ok',
        'model_loaded': True,
        'dnn_available': face_detector.dnn_net is not None,
        'haar_available': face_detector.haar_cascade is not None,
        'yolov8_available': yolov8_detector.available,
        'retinaface_available': retinaface_detector.available if retinaface_detector else False,
        'mtcnn_available': mtcnn_detector.available if mtcnn_detector else False,
        'uptime_seconds': round(time.time() - stats['uptime_start'], 2)
    })


@app.route('/api/models', methods=['GET'])
def get_models():
    """Get available detection models"""
    models_info = {
        'available_models': ['best', 'yolov8', 'retinaface', 'mtcnn', 'dnn', 'haar'],
        'default_model': 'best',
        'model_info': {
            'best': 'Auto-select best available model (recommended)',
            'yolov8': 'YOLOv8-face - State-of-the-art accuracy (derronqi/yolov8-face)',
            'retinaface': 'RetinaFace - Very accurate multi-scale detection (biubug6/Pytorch_Retinaface)',
            'mtcnn': 'MTCNN - Robust cascaded CNN (timesler/facenet-pytorch)',
            'dnn': 'OpenCV DNN ResNet SSD - Traditional DNN method',
            'haar': 'Haar Cascade - Fast traditional method (fallback)'
        },
        'recommendations': {
            'accuracy': 'yolov8, retinaface, mtcnn',
            'speed': 'yolov8, haar, dnn',
            'reliability': 'yolov8, retinaface',
            'no_install': 'haar, dnn (built into OpenCV)'
        },
        'sources': {
            'yolov8': 'https://github.com/derronqi/yolov8-face',
            'retinaface': 'https://github.com/biubug6/Pytorch_Retinaface',
            'mtcnn': 'https://github.com/timesler/facenet-pytorch'
        }
    }
    return jsonify(models_info)


def preprocess_image(image_data):
    """Convert base64 image to OpenCV format"""
    # Handle data URL format
    if ',' in image_data:
        image_data = image_data.split(',')[1]

    image_bytes = base64.b64decode(image_data)
    image = Image.open(io.BytesIO(image_bytes))

    # Convert PIL to OpenCV format
    img_array = np.array(image)
    if len(img_array.shape) == 3 and img_array.shape[-1] == 4:
        # RGBA
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)
    elif len(img_array.shape) == 3:
        # RGB
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    else:
        # Grayscale
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)

    return img_array


@app.route('/api/detect', methods=['POST'])
def detect_faces():
    """
    Detect faces in an image

    Request body:
    {
        "image": "base64_encoded_image_data",
        "model": "best" | "yolov8" | "retinaface" | "mtcnn" | "dnn" | "haar" (optional)
    }

    Response:
    {
        "faces": [...],
        "count": int,
        "processing_time_ms": float,
        "method": str
    }
    """
    try:
        data = request.get_json()

        if not data or 'image' not in data:
            return jsonify({'error': 'No image provided'}), 400

        # Preprocess image
        img_array = preprocess_image(data['image'])

        # Choose detector and method
        model = data.get('model', 'best')

        # Route to appropriate detector
        if model == 'yolov8':
            if yolov8_detector.available:
                result = yolov8_detector.detect(img_array)
            else:
                return jsonify({
                    'error': 'YOLOv8-face not available. Install: pip install onnxruntime',
                    'faces': [],
                    'count': 0,
                    'processing_time_ms': 0,
                    'method': 'yolov8'
                }), 400

        elif model == 'retinaface':
            if retinaface_detector and retinaface_detector.available:
                result = retinaface_detector.detect(img_array)
            else:
                return jsonify({
                    'error': 'RetinaFace not available. Install: pip install facenet-pytorch torch torchvision',
                    'faces': [],
                    'count': 0,
                    'processing_time_ms': 0,
                    'method': 'retinaface'
                }), 400

        elif model == 'mtcnn':
            if mtcnn_detector and mtcnn_detector.available:
                result = mtcnn_detector.detect(img_array)
            else:
                return jsonify({
                    'error': 'MTCNN not available. Install: pip install facenet-pytorch',
                    'faces': [],
                    'count': 0,
                    'processing_time_ms': 0,
                    'method': 'mtcnn'
                }), 400

        elif model == 'best':
            # Auto-select best available method (priority order)
            if yolov8_detector.available:
                result = yolov8_detector.detect(img_array)
            elif retinaface_detector and retinaface_detector.available:
                result = retinaface_detector.detect(img_array)
            elif mtcnn_detector and mtcnn_detector.available:
                result = mtcnn_detector.detect(img_array)
            elif face_detector.dnn_net is not None:
                result = face_detector.detect(img_array, method='dnn')
            else:
                # Fallback to Haar
                result = face_detector.detect(img_array, method='haar')

        else:
            # dnn or haar - use FaceDetector class
            result = face_detector.detect(img_array, method=model)

        # Update stats
        stats['total_requests'] += 1
        stats['total_faces_detected'] += result.get('count', 0)

        return jsonify(result)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/detect/all', methods=['POST'])
def detect_all_methods():
    """
    Run all available detection methods and compare results
    Useful for testing and comparison
    """
    try:
        data = request.get_json()

        if not data or 'image' not in data:
            return jsonify({'error': 'No image provided'}), 400

        img_array = preprocess_image(data['image'])
        results = {}

        # Run all available advanced methods
        if yolov8_detector.available:
            results['yolov8'] = yolov8_detector.detect(img_array)

        if retinaface_detector and retinaface_detector.available:
            results['retinaface'] = retinaface_detector.detect(img_array)

        if mtcnn_detector and mtcnn_detector.available:
            results['mtcnn'] = mtcnn_detector.detect(img_array)

        # Fallback methods
        if face_detector.dnn_net is not None:
            results['dnn'] = face_detector.detect(img_array, method='dnn')

        results['haar'] = face_detector.detect(img_array, method='haar')

        # Update stats
        stats['total_requests'] += 1
        total_faces = sum(r.get('count', 0) for r in results.values())
        stats['total_faces_detected'] += total_faces

        return jsonify({
            'results': results,
            'summary': {
                'methods_tested': len(results),
                'detection_counts': {m: r.get('count', 0) for m, r in results.items()},
                'fastest': min(results.items(), key=lambda x: x[1].get('processing_time_ms', 999)) if results else None,
                'most_detections': max(results.items(), key=lambda x: x[1].get('count', 0)) if results else None
            }
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/detect/batch', methods=['POST'])
def detect_batch():
    """
    Detect faces in multiple images

    Request body:
    {
        "images": ["base64_image_1", "base64_image_2", ...],
        "model": "best" (optional)
    }
    """
    try:
        data = request.get_json()

        if not data or 'images' not in data:
            return jsonify({'error': 'No images provided'}), 400

        model = data.get('model', 'best')
        results = []

        for img_data in data['images']:
            try:
                img_array = preprocess_image(img_data)

                if model == 'yolov8' and yolov8_detector.available:
                    result = yolov8_detector.detect(img_array)
                elif model == 'retinaface' and retinaface_detector and retinaface_detector.available:
                    result = retinaface_detector.detect(img_array)
                elif model == 'mtcnn' and mtcnn_detector and mtcnn_detector.available:
                    result = mtcnn_detector.detect(img_array)
                elif model == 'best':
                    if yolov8_detector.available:
                        result = yolov8_detector.detect(img_array)
                    elif retinaface_detector and retinaface_detector.available:
                        result = retinaface_detector.detect(img_array)
                    elif mtcnn_detector and mtcnn_detector.available:
                        result = mtcnn_detector.detect(img_array)
                    else:
                        result = face_detector.detect(img_array, method='dnn')
                else:
                    result = face_detector.detect(img_array, method=model)

                results.append(result)
            except Exception as e:
                results.append({'error': str(e), 'faces': [], 'count': 0})

        return jsonify({
            'results': results,
            'total_images': len(data['images']),
            'total_faces': sum(r.get('count', 0) for r in results)
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get API statistics"""
    return jsonify({
        **stats,
        'uptime_seconds': round(time.time() - stats['uptime_start'], 2)
    })


@app.route('/', methods=['GET'])
def index():
    """Serve frontend"""
    return send_from_directory(app.static_folder, 'index.html')


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print("=" * 70)
    print("  Face Sense API Server")
    print("  " + "=" * 68)
    print(f"  OpenCV DNN Available: {face_detector.dnn_net is not None}")
    print(f"  Haar Cascade Available: {face_detector.haar_cascade is not None}")
    print(f"  YOLOv8-face Available: {yolov8_detector.available}")
    print(f"  RetinaFace Available: {retinaface_detector.available if retinaface_detector else False}")
    print(f"  MTCNN Available: {mtcnn_detector.available if mtcnn_detector else False}")
    print("  " + "=" * 68)
    print(f"  Running on http://0.0.0.0:{port}")
    print("=" * 70)

    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)
