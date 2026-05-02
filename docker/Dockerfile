# 🐍 Python base image
FROM python:3.10-slim

# 📁 working directory
WORKDIR /app

# 📦 system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 📥 requirements copy
COPY requirements.txt .

# 📦 install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# 📁 copy project
COPY . .

# 🌐 expose FastAPI port
EXPOSE 8000

# 🚀 run app
CMD ["uvicorn", "app.fastapi_app:app", "--host", "0.0.0.0", "--port", "8000"]