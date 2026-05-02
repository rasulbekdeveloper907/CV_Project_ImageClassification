import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path

from src.model import get_model
from src.data import get_dataloaders

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    total_loss, correct, total = 0, 0, 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        preds = torch.argmax(outputs, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / len(loader), correct / total


def evaluate(model, loader):

    model.eval()

    correct, total = 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return correct / total


def main():

    train_loader, val_loader, test_loader, classes = get_dataloaders()

    model = get_model(num_classes=len(classes))

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    EPOCHS = 5
    best_acc = 0

    Path("models").mkdir(exist_ok=True)

    for epoch in range(EPOCHS):

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_acc = evaluate(model, val_loader)

        print(f"Epoch {epoch+1}")
        print("Train Loss:", train_loss)
        print("Train Acc :", train_acc)
        print("Val Acc   :", val_acc)

        if val_acc > best_acc:
            best_acc = val_acc

            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": classes
            }, "models/best_model.pth")

            print("💾 Saved!")

    print("Best Accuracy:", best_acc)


if __name__ == "__main__":
    main()