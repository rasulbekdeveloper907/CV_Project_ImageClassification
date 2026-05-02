from fastapi import FastAPI, UploadFile, File
from PIL import Image
from inference import predict_image

app = FastAPI()

@app.get("/")
def home():
    return {"message":"Vehicle Classifier API"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image = Image.open(file.file).convert("RGB")

    result = predict_image(image)

    return result