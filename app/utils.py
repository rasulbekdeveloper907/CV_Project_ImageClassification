import torch
from PIL import Image
import torchvision.transforms as transforms

from src.model import get_model
from src.data import IMAGE_SIZE

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "models/best_model.pth"


# 📦 MODEL LOAD FUNCTION
def load_model():

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

    classes = checkpoint["classes"]

    model = get_model(num_classes=len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    return model, classes


# 🎨 TRANSFORM
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])


# 🔮 PREDICT FUNCTION
def predict_image(model, classes, image: Image.Image):

    image = image.convert("RGB")
    image = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)

        confidence, pred = torch.max(probs, dim=1)

    return {
        "class": classes[pred.item()],
        "confidence": float(confidence.item())
    }