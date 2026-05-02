from PIL import Image
from app.utils import load_model, predict_image

# 📦 MODEL LOAD
model, classes = load_model()


def predict(path):

    image = Image.open(path)

    result = predict_image(model, classes, image)

    return result


if __name__ == "__main__":

    img_path = r"C:\Users\Rasulbekk\Desktop\vehicle_classifier\data\test\car\sample.jpg"

    result = predict(img_path)

    print("Prediction:", result["class"])
    print("Confidence:", result["confidence"])