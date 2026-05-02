import gradio as gr
from PIL import Image

from app.utils import load_model, predict_image

# 📦 MODEL LOAD (1 marta)
model, classes = load_model()


# 🔮 PREDICT FUNCTION
def predict(img):

    image = Image.fromarray(img)

    result = predict_image(model, classes, image)

    return result["class"], f"{result['confidence']:.4f}"


# 🌐 GRADIO INTERFACE
app = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy"),
    outputs=[
        gr.Text(label="Predicted Class"),
        gr.Text(label="Confidence")
    ],
    title="🚗 Vehicle Classifier (Car vs Motorcycle)",
    description="Upload an image and get prediction from PyTorch model",
    theme="default"
)


# 🚀 RUN
if __name__ == "__main__":
    app.launch()