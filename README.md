# 🚗 Vehicle Classification (Car vs Motorcycle)

This project is a deep learning-based image classification system that distinguishes between **cars** and **motorcycles** using a Convolutional Neural Network (CNN) built with PyTorch.

---

## 📌 Project Overview

The goal of this project is to build an end-to-end **machine learning pipeline** including:

- Data preprocessing
- Dataset loading and augmentation
- CNN model training (ResNet18-based)
- Model evaluation
- Inference system

---

## 🧠 Classes

- 🚗 Car
- 🏍 Motorcycle

---

## 📁 Project Structure

vehicle_classifier/
│
├── src/
│ ├── model.py # CNN model (ResNet18-based)
│ ├── data.py # Data loading & preprocessing
│ ├── train.py # Training pipeline
│ ├── inference.py # Model inference
│
├── data/
│ ├── train/
│ ├── val/
│ └── test/
│
├── models/
│ └── best_model.pth
│
├── notebooks/
│ ├── 01_data_preparation.ipynb
│ ├── 02_model_architecture.ipynb
│ ├── 03_training.ipynb
│ └── 04_inference.ipynb
│
└── README.md


---

## ⚙️ Technologies Used

- Python 🐍
- PyTorch 🔥
- Torchvision
- NumPy
- PIL
- Matplotlib

---

## 🧠 Model Architecture

- Base model: **ResNet18**
- Final layer modified for binary classification
- Loss function: `CrossEntropyLoss`
- Optimizer: `Adam`

---

## 📊 Training Details

- Image size: `224x224`
- Batch size: `32`
- Epochs: `5`
- Learning rate: `0.001`

---

## 📈 Training Results

| Epoch | Train Accuracy | Validation Accuracy | Loss |
|------|---------------|---------------------|------|
| 1 | 81.29% | 49.69% | 0.4536 |
| 2 | 87.74% | 82.39% | 0.3121 |
| 3 | 91.12% | 50.94% | 0.2411 |
| 4 | 91.35% | 76.10% | 0.2093 |
| 5 | 92.30% | **88.05%** | 0.1952 |

---

## 🏆 Best Model Performance

- ✅ Best Validation Accuracy: **88.05%**
- 💾 Saved model: `models/best_model.pth`

---

## 🔮 Inference Example

```python
from src.inference import predict

result = predict("test_image.jpg")

print(result)
''' 

## Output 

{
  "class": "car",
  "confidence": 0.93
}