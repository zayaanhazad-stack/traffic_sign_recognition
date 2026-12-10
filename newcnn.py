"""Check which accelerator this project will use."""

import torch

from model import get_device

if __name__ == "__main__":
    print("PyTorch:", torch.__version__)
    print("Device:", get_device())
    if torch.xpu.is_available():
        print("Intel GPU:", torch.xpu.get_device_name(0))
