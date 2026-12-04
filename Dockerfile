# Python 3.13 matches the FastAI/PyTorch pickle runtime from Colab/local training
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

# OpenMP runtime used by PyTorch CPU inference
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first so fastai does not pull ~2.5 GB of CUDA libraries
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    "torch>=2.0.0" "torchvision>=0.15.0"

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY app.py .
COPY models/*.pkl models/
COPY testing_images/ testing_images/

EXPOSE 8080

CMD ["python", "app.py"]
