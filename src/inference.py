import torch
import torchvision.transforms as transforms
from PIL import Image

from model import get_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "models/best_model.pth"

checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

classes = checkpoint["classes"]

model = get_model(num_classes=len(classes))
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])


def predict(image_path):

    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(image)
        probs = torch.softmax(output, dim=1)

        conf, pred = torch.max(probs, dim=1)

    return classes[pred.item()], float(conf.item())


if __name__ == "__main__":

    img = r"C:\Users\Rasulbekk\Desktop\New_Project\vehicle_classifier\data\test\car\sample.jpg"

    label, confidence = predict(img)

    print("Prediction:", label)
    print("Confidence:", confidence)