
import random
import json
import gc
import numpy as np
import optuna
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score
from model import MLP


# =====================================
# 1. PATHS AND CONFIGURATION
# =====================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = PROJECT_ROOT / "processed_data" / "normalized_data.npz"

RESULT_DIR = PROJECT_ROOT / "results" / "mlp_norm"
OPTUNA_DIR = RESULT_DIR / "optuna"
CHECKPOINT_DIR = RESULT_DIR / "checkpoints"

for folder in [OPTUNA_DIR, CHECKPOINT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEED = 42
N_TRIALS = 20
MAX_EPOCHS = 30
PATIENCE = 5

print("Device:", DEVICE)


# =====================================
# 2. REPRODUCIBILITY
# =====================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =====================================
# 3. LOAD NORMALIZED DATA
# =====================================

data = np.load(DATA_PATH)

X_train = torch.tensor(data["X_train_norm"], dtype=torch.float32)
y_train = torch.tensor(data["y_train"], dtype=torch.long)

X_val = torch.tensor(data["X_val_norm"], dtype=torch.float32)
y_val = torch.tensor(data["y_val"], dtype=torch.long)


# =====================================
# 4. OPTUNA OBJECTIVE
# =====================================

def objective(trial):

    set_seed(SEED + trial.number)

    # Hyperparameter search
    architectures = {
        "256-128": [256, 128],
        "256-128-64": [256, 128, 64],
        "512-256-128": [512, 256, 128]
    }

    architecture = trial.suggest_categorical(
        "architecture",
        list(architectures.keys())
    )

    hidden_sizes = architectures[architecture]

    dropout = trial.suggest_float(
        "dropout", 0.1, 0.5
    )

    learning_rate = trial.suggest_float(
        "learning_rate", 1e-4, 1e-2, log=True
    )

    batch_size = trial.suggest_categorical(
        "batch_size", [32, 64, 128]
    )

    optimizer_name = trial.suggest_categorical(
        "optimizer", ["Adam", "AdamW"]
    )

    weight_decay = trial.suggest_float(
        "weight_decay", 1e-6, 1e-2, log=True
    )

    # Data loaders
    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    # Model
    model = MLP(
        hidden_sizes=hidden_sizes,
        dropout=dropout
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    if optimizer_name == "Adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

    best_val_f1 = 0.0
    patience_counter = 0

    # Training
    for epoch in range(MAX_EPOCHS):

        model.train()

        for inputs, labels in train_loader:

            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

        # Validation
        model.eval()

        all_predictions = []
        all_labels = []

        with torch.no_grad():

            for inputs, labels in val_loader:

                inputs = inputs.to(DEVICE)

                outputs = model(inputs)
                predictions = outputs.argmax(dim=1)

                all_predictions.extend(
                    predictions.cpu().numpy()
                )

                all_labels.extend(labels.numpy())

        val_f1 = f1_score(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0
        )

        trial.report(val_f1, epoch)

        if trial.should_prune():
            raise optuna.TrialPruned()

        # Early stopping
        if val_f1 > best_val_f1:

            best_val_f1 = val_f1
            patience_counter = 0

        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            break

    print(
        f"Trial {trial.number + 1}/{N_TRIALS} "
        f"| Best Val Macro-F1: {best_val_f1:.4f}"
    )

    del model, optimizer, train_loader, val_loader
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return best_val_f1


# =====================================
# 5. RUN OPTUNA
# =====================================

if __name__ == "__main__":

    set_seed(SEED)

    study = optuna.create_study(
        study_name="mlp_norm_optimization",
        direction="maximize",
        storage=(
            f"sqlite:///{(OPTUNA_DIR / 'study.db').as_posix()}"
        ),
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=5
        )
    )

    study.optimize(
        objective,
        n_trials=N_TRIALS
    )

    # Save best parameters
    best_results = {
        "best_validation_macro_f1": study.best_value,
        "best_parameters": study.best_params
    }

    with open(
        OPTUNA_DIR / "best_parameters.json",
        "w"
    ) as file:
        json.dump(best_results, file, indent=4)

    # Save all trial results
    study.trials_dataframe().to_csv(
        OPTUNA_DIR / "all_trials.csv",
        index=False
    )

    print("\nOPTUNA COMPLETED")
    print("Best validation macro-F1:", study.best_value)
    print("Best parameters:")
    print(study.best_params)
