"""Model definition."""
import torch.nn as nn
import torchvision


def build_model(pretrained=True):
    """ResNet18 adapted to 1 input channel (grayscale) and 1 output logit (pneumonia yes/no).
    pretrained=False skips the ImageNet weights (useful for fast tests without internet)."""
    weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
    model = torchvision.models.resnet18(weights=weights)

    # first layer: RGB (3 channels) -> grayscale (1 channel).
    # Summing the 3 channel filters keeps the pretrained knowledge: a grayscale image
    # behaves like an RGB image with three identical channels.
    rgb_weights = model.conv1.weight.data                          # (64, 3, 7, 7)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.conv1.weight.data = rgb_weights.sum(dim=1, keepdim=True)  # (64, 1, 7, 7)

    # last layer: 1000 ImageNet classes -> 1 logit
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model
