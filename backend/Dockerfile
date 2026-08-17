# AI Manufacturing Quality Inspection System -- backend image.
#
# Ships with the classical-CV fallback engine (opencv/scikit-image only) so
# the container is small and works immediately. To bake in trained deep
# models instead, COPY your ml/checkpoints/*.pt files in below (or mount
# them as a volume -- see docker-compose.yml) and additionally
# `pip install -r ml/requirements-ml.txt` in a derived image.
FROM python:3.11-slim

# libgl1/libglib2.0-0: required by opencv-python-headless at runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

# The backend imports the top-level `ml` package (see
# backend/app/inference_service.py), so both directories are copied in
# keeping the same relative layout as the repo.
COPY ml ./ml
COPY backend ./backend

WORKDIR /app/backend
RUN mkdir -p app/data app/static/uploads

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
