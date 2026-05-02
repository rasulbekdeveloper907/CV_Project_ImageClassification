from fastapi import FastAPI, File, UploadFile
import torch
from PIL import Image
import io
import torchvision.transforms as transforms

from app.utils import load_model, predict_image
from src.data import IMAGE_SIZE

# ⚙️ DEVICE
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 🚀 APP
app = FastAPI(
    title="🚗 Vehicle Classifier API",
    description="Car vs Motorcycle classification using PyTorch CNN",
    version="1.0"
)

# 📦 LOAD MODEL (ONCE)
model, classes = load_model()


# 🌐 HEALTH CHECK
@app.get("/")
def home():
    return {
        "message": "Vehicle Classifier API is running 🚀",
        "classes": classes
    }


# 🔮 PREDICT ENDPOINT
@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image_bytes = await file.read()

    image = Image.open(io.BytesIO(image_bytes))

    result = predict_image(model, classes, image)

    return {
        "predicted_class": result["class"],
        "confidence": result["confidence"]
    }