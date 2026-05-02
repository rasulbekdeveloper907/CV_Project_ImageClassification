import torch
import torch.nn as nn
import torchvision

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_model(num_classes=2):
    model = torchvision.models.resnet18(weights=None)

    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model.to(DEVICE)