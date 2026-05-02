import gradio as gr
from PIL import Image

from app.utils import load_model, predict_image

# 📦 LOAD MODEL
model, classes = load_model()


# 🔮 PREDICT WRAPPER
def predict(img):

    image = Image.fromarray(img)

    result = predict_image(model, classes, image)

    return result["class"], result["confidence"]


# 🌐 GRADIO UI
app = gr.Interface(
    fn=predict,
    inputs=gr.Image(),
    outputs=["text", "text"],
    title="🚗 Vehicle Classifier",
    description="Car vs Motorcycle classification using PyTorch"
)

if __name__ == "__main__":
    app.launch()