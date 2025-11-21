# ---------------------------------------------------------
# 1. Base image with Python 3.11
# ---------------------------------------------------------
FROM python:3.11-slim

# ---------------------------------------------------------
# 2. Install system dependencies (TensorFlow, ML, MLflow)
# ---------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        python3-dev \
        git \
        && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------
# 3. Create working directory
# ---------------------------------------------------------
WORKDIR /app

# ---------------------------------------------------------
# 4. Copy project files
# ---------------------------------------------------------
COPY . /app

# ---------------------------------------------------------
# 5. Install Python dependencies
# ---------------------------------------------------------
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------
# 6. Expose MLflow UI port (optional)
# ---------------------------------------------------------
EXPOSE 5000

# ---------------------------------------------------------
# 7. Default command : training new model
#    (you can modify if needed)
# ---------------------------------------------------------
CMD ["python", "main_mlflow_new_model.py"]
