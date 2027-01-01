
import os
import random
import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
from model import MLP


# =====================================
# 1. PROJECT PATHS
# =====================================

# train.py is inside:
# model_training/normalized_model/mlp_norm/

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = PROJECT_ROOT / "processed_data" / "normalized_data.npz"

CHECKPOINT_DIR = (
    PROJECT_ROOT
    / "model_training"
    / "normalized_model"
    / "mlp_norm"
    / "checkpoints"
)

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================
# 2. REPRODUCIBILITY
# =====================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# =====================================
# 3. DEVICE CONFIGURATION
# =====================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)
print("Dataset path:", DATA_PATH)
print("Checkpoint path:", CHECKPOINT_DIR)


# =====================================
# 4. TRAINING FUNCTION
# =====================================

def train_model(
    hidden_sizes,
    dropout,
    learning_rate,
    batch_size,
    epochs=30
):

    # Load normalized dataset
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    data = np.load(DATA_PATH)

    X_train = torch.tensor(
        data["X_train_norm"], dtype=torch.float32
    )
    y_train = torch.tensor(
        data["y_train"], dtype=torch.long
    )

    X_val = torch.tensor(
        data["X_val_norm"], dtype=torch.float32
    )
    y_val = torch.tensor(
        data["y_val"], dtype=torch.long
    )

    # =====================================
    # 5. DATA LOADERS
    # =====================================

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        pin_memory=(DEVICE.type == "cuda")
    )

    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=(DEVICE.type == "cuda")
    )

    # =====================================
    # 6. MODEL INITIALIZATION
    # =====================================

    model = MLP(
        hidden_sizes=hidden_sizes,
        dropout=dropout
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    best_val_accuracy = 0.0

    # =====================================
    # 7. TRAINING LOOP
    # =====================================

    for epoch in range(epochs):

        model.train()

        total_train_loss = 0.0

        for inputs, labels in train_loader:

            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(inputs)

            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()

        # =====================================
        # 8. VALIDATION
        # =====================================

        model.eval()

        total_val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():

            for inputs, labels in val_loader:

                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(inputs)

                loss = criterion(outputs, labels)

                total_val_loss += loss.item()

                predictions = outputs.argmax(dim=1)

                correct += (
                    predictions == labels
                ).sum().item()

                total += labels.size(0)

        # Calculate metrics
        avg_train_loss = (
            total_train_loss / len(train_loader)
        )

        avg_val_loss = (
            total_val_loss / len(val_loader)
        )

        val_accuracy = correct / total

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"| Train Loss: {avg_train_loss:.4f} "
            f"| Val Loss: {avg_val_loss:.4f} "
            f"| Val Accuracy: {val_accuracy:.4f}"
        )

        # =====================================
        # 9. SAVE BEST MODEL
        # =====================================

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            torch.save(
                model.state_dict(),
                CHECKPOINT_DIR / "best_mlp.pth"
            )

    print("\nTraining completed.")
    print(
        f"Best validation accuracy: "
        f"{best_val_accuracy:.4f}"
    )

    return best_val_accuracy
