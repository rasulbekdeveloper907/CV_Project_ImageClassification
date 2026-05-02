import torch
import torchvision.transforms as transforms
from PIL import Image
import torchvision
import torch.nn as nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint = torch.load(
    "../models/best_model.pth",
    map_location=DEVICE
)

CLASS_NAMES = checkpoint["class_names"]

weights = torchvision.models.ResNet18_Weights.DEFAULT

model = torchvision.models.resnet18(weights=None)

model.fc = nn.Sequential(
    nn.Linear(model.fc.in_features,128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128,2)
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

def predict_image(image: Image.Image):

    x = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)

    confidence, pred = torch.max(probs[0], dim=0)

    return {
        "predicted_class": CLASS_NAMES[pred.item()],
        "confidence": float(confidence.item())
    }