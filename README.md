# Face Sense - Real-Time Face Detection

Aplikasi deteksi wajah real-time dengan antarmuka web modern dan backend Python API.

## ✨ Fitur

- **Deteksi Wajah Real-Time** - Deteksi wajah langsung dari webcam
- **Dual Mode** - Pilih deteksi client-side (browser) atau server-side (API)
- **Multiple Models** - YOLOv8-face, MTCNN, Haar Cascade, OpenCV DNN
- **Statistik Langsung** - FPS, jumlah wajah, waktu proses
- **UI Modern** - Desain clean dengan Tailwind CSS

## 🚀 Demo

**Live Demo:** https://your-app.onrender.com

## 📦 Deployment ke Render

### Prerequisites
- Akun [Render](https://render.com)
- Git repository (GitHub/GitLab)

### Langkah Deployment

#### Opsi 1: One-Click Deploy (Recommended)

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy)

1. Klik tombol di atas atau buka https://render.com/deploy
2. Connect repository GitHub Anda
3. Klik **New +** → **Web Service**
4. Pilih repository dan configure:
   - **Root Directory:** `backend`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `python app.py`
   - **Environment:** `Python 3.11`
5. Klik **Create Web Service**

#### Opsi 2: Manual Deploy via CLI

```bash
# Install Render CLI
npm install -g render-cli

# Login
render login

# Deploy dari backend directory
cd backend
render deploy --yes
```

#### Opsi 3: Dockerfile Deploy

1. Buat New → **Blueprint**
2. Upload file `render.yaml` dari repository
3. Klik **Apply**

### Environment Variables (Optional)

| Variable | Value | Description |
|----------|-------|-------------|
| `PORT` | `5000` | Port untuk API (diatur otomatis oleh Render) |
| `PYTHON_VERSION` | `3.11` | Python version |

### Update Frontend API URL

Setelah deployment, update `frontend/index.html`:

```javascript
// Ganti localhost dengan URL Render Anda
this.apiUrl = 'https://your-app-name.onrender.com/api';
```

Atau dengan environment variable:
```javascript
const baseUrl = window.API_URL || 'https://your-app-name.onrender.com';
this.apiUrl = baseUrl + '/api';
```

## 🛠️ Development Lokal

### Backend

```bash
cd backend
pip install -r requirements.txt
python app.py
```

Backend berjalan di `http://localhost:5000`

### Frontend

Buka `frontend/index.html` di browser, atau:

```bash
cd frontend
python -m http.server 8080
```

Frontend tersedia di `http://localhost:8080`

## 📁 Struktur Proyek

```
face-sense/
├── backend/
│   ├── app.py              # Flask API server
│   ├── requirements.txt     # Python dependencies
│   ├── Dockerfile          # Docker config untuk Render
│   └── models/
│       ├── face_detector.py      # OpenCV DNN + Haar
│       └── advanced_detector.py  # YOLOv8, MTCNN
├── frontend/
│   └── index.html          # Web application
├── render.yaml             # Render blueprint
├── Dockerfile             # Docker config (root)
├── SPEC.md               # Project specification
└── README.md             # This file
```

## 🔧 Teknologi

### Frontend
- HTML5 + CSS3 + JavaScript (ES6+)
- Tailwind CSS
- face-api.js untuk client-side detection
- WebRTC untuk akses kamera

### Backend
- Python Flask
- **YOLOv8-face** (derronqi/yolov8-face)
- OpenCV DNN + Haar Cascade
- ONNX Runtime

## 📡 API Endpoints

| Endpoint | Method | Deskripsi |
|----------|--------|-----------|
| `/api/health` | GET | Health check |
| `/api/models` | GET | List model yang tersedia |
| `/api/detect` | POST | Deteksi wajah |
| `/api/detect/all` | POST | Bandingkan semua metode |
| `/api/detect/batch` | POST | Batch detection |
| `/api/stats` | GET | Statistik API |

### Contoh Request

```bash
# Health check
curl https://your-app.onrender.com/api/health

# Deteksi wajah
curl -X POST https://your-app.onrender.com/api/detect \
  -H "Content-Type: application/json" \
  -d '{"image": "data:image/jpeg;base64,...", "model": "yolov8"}'
```

## 🎯 Model Detektor

| Model | GitHub | Akurasi | Speed |
|-------|--------|---------|-------|
| YOLOv8-face | [derronqi/yolov8-face](https://github.com/derronqi/yolov8-face) | ⭐⭐⭐⭐⭐ | Fast |
| Client (face-api.js) | - | ⭐⭐⭐ | Fastest |
| Haar Cascade | OpenCV | ⭐⭐ | Fast |

## ⚠️ Catatan Penting

### Render Free Tier
- **Sleep after 15 min** - Service akan sleep jika tidak aktif
- **Cold start ~30-60 detik** - Model loading saat pertama kali
- **750 jam/bulan** gratis

### Untuk Production
- Upgrade ke **Render Starter Plan** ($7/bulan) untuk:
  - No sleep
  - Custom domain
  - Better performance

## 🐛 Troubleshooting

### Kamera tidak berfungsi
1. Pastikan browser mengizinkan akses kamera
2. Gunakan HTTPS (diperlukan untuk getUserMedia)
3. Pastikan tidak ada aplikasi lain yang menggunakan kamera

### API tidak terhubung
1. Cek apakah service sudah wake up (cold start)
2. Cek logs di Render Dashboard
3. Verifikasi CORS settings

### Model tidak tersedia
1. Cek logs untuk error saat loading
2. Pastikan `opencv-python-headless` terinstall
3. Cek apakah `onnxruntime` berhasil diinstall

## 📄 Lisensi

MIT License

---

Made with ❤️ for Computer Vision
