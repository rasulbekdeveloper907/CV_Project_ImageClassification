import torch
import torchvision.transforms as transforms
from PIL import Image

from model import get_model

# ⚙️ DEVICE
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 📦 MODEL LOAD PATH
MODEL_PATH = "models/best_model.pth"


# 🧠 LOAD MODEL
def load_model():

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

    classes = checkpoint["classes"]

    model = get_model(num_classes=len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    return model, classes


# 🎨 TRANSFORM
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


# 🔮 PREDICT FUNCTION
def predict(image_path):

    model, classes = load_model()

    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)

        confidence, pred = torch.max(probs, dim=1)

    return {
        "class": classes[pred.item()],
        "confidence": float(confidence.item())
    }


# 🚀 TEST RUN
if __name__ == "__main__":

    img_path = r"C:\Users\Rasulbekk\Desktop\vehicle_classifier\data\test\car\sample.jpg"

    result = predict(img_path)

    print("Prediction:", result["class"])
    print("Confidence:", round(result["confidence"], 4))