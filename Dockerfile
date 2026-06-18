# Face Sense - Dockerfile for Render
# Single Dockerfile deploys both backend API and frontend

FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for OpenCV
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for caching
COPY backend/requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend code
COPY backend/ ./backend/
COPY frontend/ ./frontend/static/

# Setup static folder
ENV STATIC_FOLDER=/app/frontend/static

# Expose port (Render provides this)
EXPOSE $PORT

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:$PORT/api/health || exit 1

# Run the application
CMD ["python", "-c", "
import sys
sys.path.insert(0, '/app/backend')
from app import app
app.run(host='0.0.0.0', port=int('$PORT'), debug=False)
"]
