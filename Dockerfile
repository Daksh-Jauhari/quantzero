FROM python:3.11-slim

WORKDIR /app

# libgomp1 is required at runtime by the CPU build of PyTorch (OpenMP).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install the CPU-only PyTorch wheels first. Cloud Run has no GPU, and the
# default PyPI torch build pulls multi-GB CUDA packages that bloat the image
# and slow (or break) the Cloud Build step. The CPU index keeps it ~10x smaller.
RUN pip install --no-cache-dir \
        torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Cloud Run injects $PORT (defaults to 8080); honor it instead of hardcoding.
ENV PORT=8080
EXPOSE 8080
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
