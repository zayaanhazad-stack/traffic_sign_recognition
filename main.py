"""Train the CNN, save the best validation checkpoint, and test it once."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn

from data import make_loaders
from model import TrafficSignCNN, get_device, load_model
from report import save_curves, save_test_report

ROOT = Path(__file__).resolve().parent


def run_epoch(model, loader, criterion, device, optimizer=None, collect_predictions=False):
    training = optimizer is not None
    model.train(training)
    total_loss, total_correct, total_images = 0.0, 0, 0
    targets, predictions = [], []
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if device.type == "xpu":
                images = images.contiguous(memory_format=torch.channels_last)
            if training:
                optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            batch_loss = loss.item()
            if not math.isfinite(batch_loss):
                raise RuntimeError(f"Non-finite {'training' if training else 'evaluation'} loss on {device}.")
            if training:
                loss.backward()
                optimizer.step()

            predicted = logits.argmax(dim=1)
            total_loss += batch_loss * labels.size(0)
            total_correct += (predicted == labels).sum().item()
            total_images += labels.size(0)
            if collect_predictions:
                targets.append(labels.cpu())
                predictions.append(predicted.cpu())

    metrics = {"loss": total_loss / total_images, "accuracy": total_correct / total_images}
    if collect_predictions:
        return metrics, torch.cat(targets), torch.cat(predictions)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cuda", "xpu", "mps", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Use small real-data subsets")
    args = parser.parse_args()
    epochs = args.epochs if args.epochs is not None else (1 if args.smoke else 10)
    if epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive.")
    output = args.output_dir
    if output is None:
        output = ROOT / "runs" / "smoke" if args.smoke else ROOT
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "model.pth"

    torch.manual_seed(args.seed)
    device = get_device() if args.device == "auto" else torch.device(args.device)
    print(f"Device: {device} | run: {'smoke' if args.smoke else 'full'}", flush=True)
    train, validation, test = make_loaders(args.data_dir, args.batch_size, args.seed, args.smoke)
    print(f"Images: {len(train.dataset)} train, {len(validation.dataset)} validation, "
          f"{len(test.dataset)} test", flush=True)
    model = TrafficSignCNN().to(device)
    if device.type == "xpu":
        # Use a GPU-friendly layout without changing the tensor shape or architecture.
        model = model.to(memory_format=torch.channels_last)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.5)
    history_path = output / "history.json"
    print(f"Epochs: {epochs} | batch size: {args.batch_size} | Adam | "
          "CrossEntropyLoss | StepLR: halve LR every 7 epochs", flush=True)

    history = []
    best_loss = float("inf")
    best_epoch = None
    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(model, train, criterion, device, optimizer)
        val_metrics = run_epoch(model, validation, criterion, device)
        row = {"epoch": epoch, "learning_rate": scheduler.get_last_lr()[0], "train_loss": train_metrics["loss"],
               "train_accuracy": train_metrics["accuracy"], "val_loss": val_metrics["loss"],
               "val_accuracy": val_metrics["accuracy"]}
        history.append(row)
        if val_metrics["loss"] < best_loss:
            best_loss, best_epoch = val_metrics["loss"], epoch
            torch.save(model.state_dict(), checkpoint)
        temporary_history = history_path.with_suffix(".tmp")
        temporary_history.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        temporary_history.replace(history_path)
        print(f"Epoch {epoch:02d}/{epochs} | LR {row['learning_rate']:.6f} | "
              f"Train loss {row['train_loss']:.4f} | Val loss {row['val_loss']:.4f} | "
              f"Train accuracy {row['train_accuracy']:.2%} | "
              f"Val accuracy {row['val_accuracy']:.2%}", flush=True)
        scheduler.step()

    if best_epoch is None:
        raise RuntimeError("No epoch produced a finite best validation loss.")

    save_curves(history, output)
    best_model = load_model(checkpoint, device)
    if device.type == "xpu":
        best_model = best_model.to(memory_format=torch.channels_last)
    test_metrics, targets, predictions = run_epoch(
        best_model, test, criterion, device, collect_predictions=True
    )
    test_metrics.update(save_test_report(targets, predictions, output))
    results = {"smoke": args.smoke, "seed": args.seed, "device": str(device),
               "best_epoch": best_epoch, "history": history, "test": test_metrics,
               "images": {"train": len(train.dataset), "validation": len(validation.dataset),
                          "test": len(test.dataset)}}
    (output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Test (best epoch {best_epoch}): {test_metrics}", flush=True)
    print(f"Saved artifacts to {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
