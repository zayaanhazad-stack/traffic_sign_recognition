"""One preprocessing and prediction path for Flask and webcam images."""

import csv
from pathlib import Path

import torch

from data import image_tensor
from model import NUM_CLASSES, get_device, load_model

ROOT = Path(__file__).resolve().parent


def default_checkpoint():
    local_checkpoint = ROOT / "model.pth"
    if local_checkpoint.is_file():
        return local_checkpoint
    return ROOT / "pretrained" / "model.pth"


class Predictor:
    def __init__(self, checkpoint=None):
        self.device = get_device()
        self.model = load_model(checkpoint if checkpoint is not None else default_checkpoint(), self.device)
        with (ROOT / "labels.csv").open(newline="", encoding="utf-8-sig") as file:
            self.labels = {int(row["ClassId"]): row["Name"] for row in csv.DictReader(file)}
        if set(self.labels) != set(range(NUM_CLASSES)):
            raise ValueError("labels.csv must contain all GTSRB class IDs.")

    @torch.inference_mode()
    def predict(self, image):
        batch = image_tensor(image.convert("RGB")).unsqueeze(0).to(self.device)
        probabilities = self.model(batch).softmax(dim=1)
        confidence, index = probabilities[0].max(dim=0)
        return self.labels[index.item()], confidence.item()
