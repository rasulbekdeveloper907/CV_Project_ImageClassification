import torch
import matplotlib.pyplot as plt

MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)


def denormalize(x):
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)

    return x * std + mean


def show_images(images, labels, class_names):

    plt.figure(figsize=(10, 5))

    for i in range(min(8, len(images))):

        plt.subplot(2, 4, i + 1)

        img = denormalize(images[i]).permute(1, 2, 0).numpy()

        plt.imshow(img)

        plt.title(class_names[labels[i]])

        plt.axis("off")

    plt.tight_layout()
    plt.show()