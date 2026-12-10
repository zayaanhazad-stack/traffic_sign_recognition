"""The original CNN topology, expressed as a PyTorch module."""

import torch
from torch import nn

NUM_CLASSES = 43


class TrafficSignCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 60, kernel_size=5), nn.ReLU(),
            nn.Conv2d(60, 60, kernel_size=5), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(60, 30, kernel_size=3), nn.ReLU(),
            nn.Conv2d(30, 30, kernel_size=3), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.5),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(30 * 4 * 4, 500), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(500, NUM_CLASSES),
        )

    def forward(self, images):
        # CrossEntropyLoss expects raw class scores (logits).
        return self.classifier(self.features(images))


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.xpu.is_available():
        return torch.device("xpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(checkpoint, device):
    model = TrafficSignCNN()
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    return model.to(device).eval()
