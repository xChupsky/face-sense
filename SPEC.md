# Face Detection Real-Time Web Application

## Project Overview

**Project Name:** Face Sense - Real-Time Face Detection System
**Type:** Full-stack web application with Python ML API
**Core Functionality:** Real-time face detection using webcam with a sleek web interface powered by Python backend
**Target Users:** Developers, students, anyone wanting to see face detection in action

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Frontend (HTML/CSS/JS)                   │
│         Camera Stream → Canvas Overlay → Display           │
└─────────────────────────────┬───────────────────────────────┘
                              │ HTTP/REST
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                   Backend (Python Flask)                   │
│           Advanced Face Detection Models                     │
│    YOLOv8-face | RetinaFace | MTCNN | OpenCV DNN           │
└─────────────────────────────────────────────────────────────┘
```

---

## Technical Stack

### Backend
- **Framework:** Python Flask
- **Face Detection Models:**
  - **YOLOv8-face** - State-of-the-art accuracy (derronqi/yolov8-face)
  - **RetinaFace** - Very accurate multi-scale (biubug6/Pytorch_Retinaface)
  - **MTCNN** - Robust cascaded CNN (timesler/facenet-pytorch)
  - **OpenCV DNN** - ResNet SSD (fallback)
  - **Haar Cascade** - Traditional method (fallback)
- **Image Processing:** PIL, NumPy, OpenCV
- **Port:** 5000

### Frontend
- **Structure:** Single HTML file with embedded CSS/JS
- **Styling:** Modern dark theme with neon accents
- **Real-time:** Canvas overlay for face boxes
- **Camera:** WebRTC getUserMedia API

---

## Design Specification

### Visual Style: "Cyberpunk Vision"
- Dark background with subtle grid pattern
- Neon cyan (#00fff5) as primary accent
- Neon purple (#8b5cf6) as secondary
- Neon green (#22c55e) for detected faces
- Neon yellow (#facc15) for processing indicator

### Color Palette
```
Background:    #0a0a0f
Surface:       #1a1a2e
Surface Light: #16213e
Primary:       #00fff5 (Cyan)
Secondary:     #8b5cf6 (Purple)
Success:       #22c55e (Green)
Warning:       #facc15 (Yellow)
Text Primary:  #ffffff
Text Muted:    #94a3b8
```

### Typography
- **Primary Font:** 'Orbitron', sans-serif (futuristic)
- **Secondary Font:** 'Rajdhani', sans-serif
- **Monospace:** 'JetBrains Mono' for stats

### Layout
```
┌─────────────────────────────────────────────────────────┐
│  HEADER: Logo + Title + Status Indicator               │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  ┌─────────────────────────────────────────────────┐   │
│  │                                                  │   │
│  │           VIDEO FEED / CANVAS                   │   │
│  │           (16:9 aspect ratio)                   │   │
│  │                                                  │   │
│  └─────────────────────────────────────────────────┘   │
│                                                         │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐   │
│  │  Faces   │ │   FPS    │ │  Status  │ │  Model   │   │
│  │ Detected │ │   Rate   │ │  State   │ │   Info   │   │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘   │
│                                                         │
│  ┌─────────────────────────────────────────────────┐   │
│  │              CONTROL PANEL                       │   │
│  │  [Start Camera] [Stop] [Toggle Box] [Toggle]   │   │
│  └─────────────────────────────────────────────────┘   │
│                                                         │
├─────────────────────────────────────────────────────────┤
│  FOOTER: Model Info + API Status                        │
└─────────────────────────────────────────────────────────┘
```

---

## Functionality Specification

### Core Features

1. **Webcam Access**
   - Request camera permission via WebRTC
   - Support front/back camera selection
   - Handle camera permission denied gracefully

2. **Real-Time Face Detection**
   - Stream video frames to Python API
   - Return bounding boxes with confidence scores
   - Support multiple face detection
   - Minimum face size: 30x30 pixels

3. **Visual Overlay**
   - Draw colored rectangles around detected faces
   - Display confidence percentage
   - Smooth animation on face tracking
   - Toggle face box visibility

4. **Detection Models**
   - **Client-side (face-api.js):** Fast, no server load
   - **YOLOv8-face:** State-of-the-art accuracy
   - **RetinaFace:** Very accurate multi-scale detection
   - **MTCNN:** Robust cascaded CNN

5. **Statistics Dashboard**
   - Live face count
   - FPS (frames per second) counter
   - Detection confidence average
   - Session duration

6. **Controls**
   - Start/Stop camera
   - Toggle face boxes
   - Toggle detection model
   - Reset statistics

### API Endpoints

```
POST /api/detect
  Request: { "image": base64_image_data, "model": "yolov8|retinaface|mtcnn|best" }
  Response: {
    "faces": [
      { "x": int, "y": int, "width": int, "height": int, "confidence": float }
    ],
    "count": int,
    "processing_time_ms": float
  }

GET /api/health
  Response: { "status": "ok", "model_loaded": bool, "yolov8_available": bool, ... }

GET /api/models
  Response: { "available_models": [...], "model_info": {...}, "recommendations": {...} }
```

---

## Component Specification

### Header Component
- Logo: Animated face icon with pulse effect
- Title: "Face Sense" with neon glow
- Status LED: Green (connected), Yellow (processing), Red (error)

### Video Container
- Aspect ratio: 16:9 (responsive)
- Border: 2px solid with neon glow
- Corner accents: Decorative brackets
- Placeholder: Dashed border when inactive

### Stats Cards
- Glass-morphism background
- Icon + value + label layout
- Subtle hover glow effect
- Real-time number animation

### Control Buttons
- Pill-shaped with gradient border
- Icon + text
- States: default, hover, active, disabled
- Neon glow on hover

### Footer
- Model info display
- API connection status
- Version number

---

## Acceptance Criteria

1. ✅ Application loads without errors
2. ✅ Camera permission request appears on start
3. ✅ Video stream displays in browser
4. ✅ Face detection works in real-time (client-side)
5. ✅ Server-side API correctly identifies faces
6. ✅ Face boxes display with correct bounding boxes
7. ✅ Statistics update in real-time
8. ✅ All buttons functional
9. ✅ Responsive on desktop (mobile optional)
10. ✅ Error handling for camera access denied
11. ✅ FPS counter shows reasonable values (15-30 fps)
12. ✅ Dark theme with neon accents applied correctly
13. ✅ YOLOv8-face detection works (with onnxruntime)
14. ✅ RetinaFace detection works (with facenet-pytorch)
15. ✅ MTCNN detection works (with facenet-pytorch)

---

## File Structure

```
UAS CV/
├── SPEC.md                    # This file
├── README.md                  # Project documentation
├── backend/
│   ├── app.py                 # Flask API server
│   ├── requirements.txt       # Python dependencies
│   └── models/
│       ├── face_detector.py   # OpenCV DNN + Haar fallback
│       └── advanced_detector.py # YOLOv8, RetinaFace, MTCNN
└── frontend/
    └── index.html             # Single-file web app
```

---

## Model Sources

| Model | GitHub | Description |
|-------|--------|-------------|
| YOLOv8-face | [derronqi/yolov8-face](https://github.com/derronqi/yolov8-face) | State-of-the-art face detection |
| RetinaFace | [biubug6/Pytorch_Retinaface](https://github.com/biubug6/Pytorch_Retinaface) | Very accurate multi-scale detection |
| MTCNN | [timesler/facenet-pytorch](https://github.com/timesler/facenet-pytorch) | Robust cascaded CNN |
