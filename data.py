"""Shared image preprocessing and loaders for the official GTSRB splits."""

from collections import defaultdict
from pathlib import Path
import random

from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import GTSRB
from torchvision.transforms import RandomAffine
from torchvision.transforms.functional import to_tensor


def prepare_image(image):
    """Match the original CNN's grayscale, equalized 32 by 32 input."""
    gray = image.resize((32, 32), Image.Resampling.BILINEAR).convert("L")
    return ImageOps.equalize(gray)


def image_tensor(image):
    return to_tensor(prepare_image(image))


class TrafficSignDataset(Dataset):
    def __init__(self, source, indices, augment=False):
        self.source = source
        self.indices = indices
        self.augmentation = (
            RandomAffine(10, translate=(0.1, 0.1), scale=(0.8, 1.2), shear=6)
            if augment else None
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, label = self.source[self.indices[index]]
        image = prepare_image(image)
        if self.augmentation is not None:
            image = self.augmentation(image)
        return to_tensor(image), label


def split_training(source, seed):
    # Consecutive photos of one sign share a track ID in GTSRB filenames.
    # Keep each track entirely in training or validation.
    by_class = defaultdict(lambda: defaultdict(list))
    for index, (filename, label) in enumerate(source._samples):
        track = Path(filename).stem.split("_")[0]
        by_class[label][track].append(index)

    rng = random.Random(seed)
    train, validation = [], []
    for tracks in by_class.values():
        groups = list(tracks.values())
        rng.shuffle(groups)
        count = min(len(groups) - 1, max(1, round(0.2 * len(groups))))
        for group in groups[:count]:
            validation.extend(group)
        for group in groups[count:]:
            train.extend(group)
    return train, validation


def make_loaders(root, batch_size, seed, smoke=False):
    source = GTSRB(root, split="train", download=True)
    test_source = GTSRB(root, split="test", download=True)
    train, validation = split_training(source, seed)
    test = range(len(test_source))
    if smoke:
        rng = random.Random(seed)
        train = rng.sample(train, 128)
        validation = rng.sample(validation, 64)
        test = rng.sample(test, 64)

    return (
        DataLoader(TrafficSignDataset(source, train, augment=True), batch_size, shuffle=True),
        DataLoader(TrafficSignDataset(source, validation), batch_size),
        DataLoader(TrafficSignDataset(test_source, test), batch_size),
    )
