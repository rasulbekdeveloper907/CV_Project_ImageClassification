# 🐍 Base Python image
FROM python:3.10-slim

# 📁 working directory
WORKDIR /app

# ⚙️ system dependencies (PyTorch + PIL uchun kerak)
RUN apt-get update && apt-get install -y \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# 📦 requirements copy
COPY requirements.txt .

# 📦 install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# 📁 project copy
COPY . .

# 🌐 FastAPI port
EXPOSE 8000

# 🚀 run FastAPI app
CMD ["uvicorn", "app.fastapi_app:app", "--host", "0.0.0.0", "--port", "8000"]