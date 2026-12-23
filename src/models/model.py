
import torch.nn as nn
from torchvision import models


NUM_CLASSES = 5


def create_model(num_classes=NUM_CLASSES, pretrained=True):
    """
    Creates a ResNet18 model adapted to our food classification task.

    Args:
        num_classes: Number of output classes.
        pretrained: Whether to use ImageNet pretrained weights.

    Returns:
        A ResNet18 model.
    """

    # Load ResNet18
    weights = (
        models.ResNet18_Weights.DEFAULT
        if pretrained
        else None
    )

    model = models.resnet18(weights=weights)

    # Replace the final classification layer
    in_features = model.fc.in_features

    model.fc = nn.Linear(
        in_features,
        num_classes
    )

    return model
