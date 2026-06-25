# WebRTC Tracker

A simple people-tracking demo built with Streamlit, WebRTC, and YOLOv8.

## What it does

- Opens your camera in the browser
- Runs YOLOv8 people tracking in real time
- Shows live stats for:
  - unique people IDs
  - currently visible people
  - total tracked people
- Displays tracked person history and per-person details

## Local setup

### 1. Create a virtual environment

```bash
python -m venv venv
```

### 2. Activate it

On Windows PowerShell:

```bash
.\venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
python main.py
```

Then open:

- http://localhost:8501

## Docker setup

The project also includes Docker Compose for local demo use.

### Build and start

```bash
docker compose up --build
```

Then open:

- http://localhost:8501

### Notes

- The first Docker build may take a while because it installs Python packages and downloads YOLO weights.
- The Docker image now ignores your local `venv/` folder and other build noise via `.dockerignore`, so builds are much smaller and faster.

## Project structure

- `frontend/app.py` - Streamlit UI and local tracking flow
- `core/engine.py` - YOLO tracking engine
- `api/server.py` - FastAPI API endpoints
- `main.py` - Streamlit launcher

## Troubleshooting

- If the camera does not start, allow browser camera permissions.
- If Docker build feels slow, make sure your local `venv/` is not being sent into the build context.
- If you want to run the old API server by itself, start `api/server.py` with Uvicorn.
