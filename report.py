"""Create plots and compute test metrics from observed predictions."""

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from model import NUM_CLASSES


def save_curves(history, output):
    for metric in ("loss", "accuracy"):
        fig, ax = plt.subplots()
        epochs = range(1, len(history) + 1)
        ax.plot(epochs, [row["train_" + metric] for row in history], "o-", label="Training")
        ax.plot(epochs, [row["val_" + metric] for row in history], "o-", label="Validation")
        ax.set(xlabel="Epoch", ylabel=metric.capitalize(), xticks=list(epochs))
        if metric == "accuracy":
            ax.set_ylim(0, 1)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / f"{metric}.png", dpi=150)
        plt.close(fig)


def save_test_report(targets, predictions, output):
    counts = torch.bincount(targets * NUM_CLASSES + predictions, minlength=NUM_CLASSES ** 2)
    matrix = counts.reshape(NUM_CLASSES, NUM_CLASSES)
    true_positives = matrix.diag().float()
    support = matrix.sum(dim=1)
    predicted = matrix.sum(dim=0)
    precision = true_positives / predicted.clamp_min(1)
    recall = true_positives / support.clamp_min(1)
    f1 = 2 * true_positives / (support + predicted).clamp_min(1)

    with (output / "classification_report.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["class_id", "precision", "recall", "f1", "support"])
        for label in range(NUM_CLASSES):
            writer.writerow([label, precision[label].item(), recall[label].item(),
                             f1[label].item(), support[label].item()])
        writer.writerow(["macro", precision.mean().item(), recall.mean().item(),
                         f1.mean().item(), support.sum().item()])

    fig, ax = plt.subplots(figsize=(11, 10))
    colors = ax.imshow(matrix.numpy(), cmap="Blues")
    ticks = range(0, NUM_CLASSES, 2)
    ax.set(xlabel="Predicted class ID", ylabel="True class ID", title="GTSRB test confusion matrix",
           xticks=list(ticks), yticks=list(ticks))
    fig.colorbar(colors, ax=ax, label="Images")
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    return {"macro_precision": precision.mean().item(), "macro_recall": recall.mean().item(),
            "macro_f1": f1.mean().item()}
