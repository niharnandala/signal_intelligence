
import json
import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    log_loss,
    cohen_kappa_score,
    matthews_corrcoef
)
from sklearn.preprocessing import label_binarize

from model import MLP


# =====================================
# 1. PATHS
# =====================================

ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = ROOT / "processed_data" / "normalized_data.npz"

RESULT_DIR = ROOT / "results" / "mlp_norm"
CHECKPOINT_DIR = RESULT_DIR / "checkpoints"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEED = 42
EPOCHS = 30
PATIENCE = 5

CLASS_NAMES = ["BPSK", "QPSK", "8PSK", "QAM16", "QAM64"]


# =====================================
# 2. BEST OPTUNA PARAMETERS
# =====================================

HIDDEN_SIZES = [512, 256, 128]
DROPOUT = 0.225265
LEARNING_RATE = 0.000766
BATCH_SIZE = 64
WEIGHT_DECAY = 0.000056
OPTIMIZER_NAME = "Adam"


# =====================================
# 3. REPRODUCIBILITY
# =====================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# =====================================
# 4. LOAD DATA
# =====================================

data = np.load(DATA_PATH)

X_train = torch.tensor(data["X_train_norm"], dtype=torch.float32)
y_train = torch.tensor(data["y_train"], dtype=torch.long)

X_val = torch.tensor(data["X_val_norm"], dtype=torch.float32)
y_val = torch.tensor(data["y_val"], dtype=torch.long)

X_test = torch.tensor(data["X_test_norm"], dtype=torch.float32)
y_test = data["y_test"]

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

val_loader = DataLoader(
    TensorDataset(X_val, y_val),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

test_loader = DataLoader(
    TensorDataset(X_test, torch.tensor(y_test, dtype=torch.long)),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)


# =====================================
# 5. MODEL
# =====================================

model = MLP(
    hidden_sizes=HIDDEN_SIZES,
    dropout=DROPOUT
).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# =====================================
# 6. TRAIN AND SELECT BEST EPOCH
# =====================================

best_val_f1 = -1
best_epoch = 0
patience_counter = 0

history = []

start_time = time.time()

for epoch in range(EPOCHS):

    model.train()
    train_loss = 0

    for inputs, labels in train_loader:

        inputs = inputs.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    # Validation
    model.eval()

    val_loss = 0
    val_predictions = []
    val_labels = []

    with torch.no_grad():

        for inputs, labels in val_loader:

            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(inputs)

            val_loss += criterion(outputs, labels).item()

            val_predictions.extend(
                outputs.argmax(dim=1).cpu().numpy()
            )

            val_labels.extend(labels.cpu().numpy())

    avg_train_loss = train_loss / len(train_loader)
    avg_val_loss = val_loss / len(val_loader)

    val_macro_f1 = f1_score(
        val_labels,
        val_predictions,
        average="macro",
        zero_division=0
    )

    history.append({
        "epoch": epoch + 1,
        "train_loss": avg_train_loss,
        "val_loss": avg_val_loss,
        "val_macro_f1": val_macro_f1
    })

    print(
        f"Epoch {epoch+1}/{EPOCHS} | "
        f"Train Loss: {avg_train_loss:.4f} | "
        f"Val Loss: {avg_val_loss:.4f} | "
        f"Val Macro-F1: {val_macro_f1:.4f}"
    )

    if val_macro_f1 > best_val_f1:

        best_val_f1 = val_macro_f1
        best_epoch = epoch + 1
        patience_counter = 0

        torch.save(
            model.state_dict(),
            CHECKPOINT_DIR / "best_mlp_optuna.pth"
        )

    else:
        patience_counter += 1

    if patience_counter >= PATIENCE:
        print("Early stopping.")
        break


training_time = time.time() - start_time

pd.DataFrame(history).to_csv(
    RESULT_DIR / "training_history.csv",
    index=False
)

print("\nBest epoch:", best_epoch)
print("Best validation macro-F1:", best_val_f1)


# =====================================
# 7. LOAD BEST MODEL
# =====================================

model.load_state_dict(
    torch.load(
        CHECKPOINT_DIR / "best_mlp_optuna.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()


# =====================================
# 8. TEST EVALUATION
# =====================================

y_true = []
y_pred = []
y_prob = []

with torch.no_grad():

    for inputs, labels in test_loader:

        inputs = inputs.to(DEVICE)

        logits = model(inputs)

        probabilities = torch.softmax(logits, dim=1)

        predictions = logits.argmax(dim=1)

        y_true.extend(labels.numpy())
        y_pred.extend(predictions.cpu().numpy())
        y_prob.extend(probabilities.cpu().numpy())


y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_prob = np.array(y_prob)


# =====================================
# 9. CALCULATE METRICS
# =====================================

metrics = {
    "accuracy": accuracy_score(y_true, y_pred),

    "macro_precision": precision_score(
        y_true, y_pred, average="macro", zero_division=0
    ),

    "macro_recall": recall_score(
        y_true, y_pred, average="macro", zero_division=0
    ),

    "macro_f1": f1_score(
        y_true, y_pred, average="macro", zero_division=0
    ),

    "weighted_precision": precision_score(
        y_true, y_pred, average="weighted", zero_division=0
    ),

    "weighted_recall": recall_score(
        y_true, y_pred, average="weighted", zero_division=0
    ),

    "weighted_f1": f1_score(
        y_true, y_pred, average="weighted", zero_division=0
    ),

    "roc_auc_ovr_macro": roc_auc_score(
        y_true,
        y_prob,
        multi_class="ovr",
        average="macro"
    ),

    "log_loss": log_loss(
        y_true, y_prob, labels=np.arange(5)
    ),

    "cohen_kappa": cohen_kappa_score(y_true, y_pred),

    "matthews_corrcoef": matthews_corrcoef(y_true, y_pred),

    "best_epoch": best_epoch,

    "training_time_seconds": training_time,

    "model_parameters": sum(
        p.numel() for p in model.parameters()
    )
}


# =====================================
# 10. SAVE RESULTS
# =====================================

with open(RESULT_DIR / "test_metrics.json", "w") as f:
    json.dump(
        {k: float(v) for k, v in metrics.items()},
        f,
        indent=4
    )

report = classification_report(
    y_true,
    y_pred,
    labels=np.arange(5),
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    RESULT_DIR / "classification_report.csv"
)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=np.arange(5)
)

pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
).to_csv(RESULT_DIR / "confusion_matrix.csv")


# Confusion matrix plot
fig, ax = plt.subplots(figsize=(7, 6))

im = ax.imshow(cm, cmap="Blues")

ax.set_xticks(range(5), CLASS_NAMES, rotation=45)
ax.set_yticks(range(5), CLASS_NAMES)

ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")
ax.set_title("MLP-Norm Test Confusion Matrix")

for i in range(5):
    for j in range(5):
        ax.text(j, i, cm[i, j], ha="center", va="center")

fig.colorbar(im)
fig.tight_layout()

fig.savefig(
    RESULT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close(fig)


# =====================================
# 11. PRINT RESULTS
# =====================================

print("\n========== FINAL TEST RESULTS ==========")

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        zero_division=0
    )
)

print("\nResults saved in:", RESULT_DIR)
