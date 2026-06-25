FROM python:3.10-slim

# Instalacja narzędzi systemowych, kodeków wideo (FFmpeg) i szyfrowania (SRTP) dla WebRTC
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    build-essential \
    python3-dev \
    pkg-config \
    libsrtp2-dev \
    libavformat-dev \
    libavcodec-dev \
    libavdevice-dev \
    libavutil-dev \
    libswscale-dev \
    libavfilter-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

# Wymuszamy pobieranie gotowych binarek, żeby uniknąć kompilowania C++ na lokalnej maszynie
RUN pip install --no-cache-dir --prefer-binary -r requirements.txt

COPY . .

# Automatyczne pobranie oficjalnych wag modelu YOLO na etapie budowy
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

CMD ["bash"]