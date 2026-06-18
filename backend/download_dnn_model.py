"""
Download OpenCV DNN Face Detection Model
"""
import urllib.request
import os

model_dir = os.path.dirname(os.path.abspath(__file__))

# Try different sources for the caffemodel
urls = [
    'https://github.com/opencv/opencv_3rdparty/raw/dnn/opencv_face_detector.caffemodel',
    'https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples/master/face_detector/opencv_face_detector.caffemodel',
]

filename = os.path.join(model_dir, 'opencv_face_detector.caffemodel')

for url in urls:
    print(f'Trying: {url}')
    try:
        urllib.request.urlretrieve(url, filename)
        size = os.path.getsize(filename)
        print(f'Downloaded: {size} bytes')
        break
    except Exception as e:
        print(f'Failed: {e}')

print('Done!')
