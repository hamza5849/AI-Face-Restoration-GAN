# Build the web page
FROM node:22-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Run the API, which also serves the web page
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PORT=8080
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch is far smaller than the default build.
# Keep these versions the same as in requirements.txt.
RUN pip install --no-cache-dir torch==2.16.0 torchvision==0.29.2 \
    --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY gfpgan/ gfpgan/
COPY backend/ backend/
# Download the AI models now, and stop the build if they do not load
RUN python -c "import backend.app"

COPY --from=frontend /frontend/dist frontend/dist

EXPOSE 8080

# One worker holds one copy of the model; threads keep the page responsive
# while a photo is being restored.
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 8 --timeout 300 backend.app:app"]
