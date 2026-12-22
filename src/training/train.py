
"""Train the ANN using labeled data."""

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

from src.models.ANN import ANN


def train_model(X,y,seed=42,epochs=20,batch_size=64,learning_rate=0.001,device=None):
    # Reproducibility
    torch.manual_seed(seed)
    device = "cpu"
    # Convert NumPy arrays into PyTorch tensors
    X_tensor = torch.as_tensor(X, dtype=torch.float32)
    y_tensor = torch.as_tensor(y, dtype=torch.long)

    # Create dataset and batches
    dataset = TensorDataset(X_tensor, y_tensor)

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader = DataLoader(dataset,batch_size=batch_size,shuffle=True,generator=generator)

    # Build a fresh model
    model = ANN().to(device)

    # Loss function
    criterion = nn.CrossEntropyLoss()

    # Adam optimizer
    optimizer = torch.optim.Adam( model.parameters(),lr=learning_rate)

    history = {"loss": []}

    # Training loop
    for epoch in range(epochs):

        model.train()

        total_loss = 0.0
        total_samples = 0

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            # 1. Clear previous gradients
            optimizer.zero_grad()

            # 2. Forward propagation
            logits = model(X_batch)

            # 3. Calculate loss
            loss = criterion(logits, y_batch)

            # 4. Backpropagation
            loss.backward()

            # 5. Update parameters
            optimizer.step()

            total_loss += loss.item() * X_batch.size(0)
            total_samples += X_batch.size(0)

        epoch_loss = total_loss / total_samples
        history["loss"].append(epoch_loss)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Loss: {epoch_loss:.4f}"
        )

    return model, history
