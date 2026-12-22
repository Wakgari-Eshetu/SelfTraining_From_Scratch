

import numpy as np
import torch


def calculate_accuracy(model, X, y, batch_size=256):


    model.eval()

    X = torch.as_tensor(X, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.long)

    correct = 0
    total = 0

    with torch.no_grad():

        for start in range(0, len(X), batch_size):

            images = X[start:start + batch_size]
            labels = y[start:start + batch_size]

            logits = model(images)

            predictions = torch.argmax(logits, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    if total == 0:
        raise ValueError("Cannot calculate accuracy on empty data.")

    return correct / total


def calculate_pseudo_label_accuracy(
    pseudo_labels,
    true_labels
):
    """
    Measure the correctness of accepted pseudo-labels.

    True labels are used only for evaluation.
    """

    if len(pseudo_labels) != len(true_labels):
        raise ValueError("Label arrays must have equal lengths.")

    if len(pseudo_labels) == 0:
        return float("nan")

    return np.mean(
        np.asarray(pseudo_labels) == np.asarray(true_labels)
    )


def calculate_accepted_count(accepted_mask):
    """Count accepted pseudo-labels."""

    return int(np.sum(accepted_mask))


def calculate_class_distribution(pseudo_labels, num_classes=10):
    """Count pseudo-labels belonging to each class."""

    return np.bincount(
        np.asarray(pseudo_labels, dtype=np.int64),
        minlength=num_classes
    )
