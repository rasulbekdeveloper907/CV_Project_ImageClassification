import gradio as gr
from PIL import Image
from inference import predict_image

def predict(img):
    return predict_image(img)

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs="json"
)

demo.launch()