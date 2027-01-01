
import numpy as np
from pathlib import Path

# -----------------------------
# 1. File locations
# -----------------------------

DATA_PATH = Path("processed_data/positive_snr.npz")
OUTPUT_DIR = Path("processed_data")
OUTPUT_DIR.mkdir(exist_ok=True)

# Required modulation types
MODULATIONS = ["BPSK", "QPSK", "8PSK", "QAM16", "QAM64"]

# Reproducible shuffle
rng = np.random.default_rng(42)

# -----------------------------
# 2. Load positive SNR data
# -----------------------------

data = np.load(DATA_PATH)

train_X, train_y, train_snr = [], [], []
val_X, val_y, val_snr = [], [], []
test_X, test_y, test_snr = [], [], []

# Assign class numbers
class_to_id = {
    mod: i for i, mod in enumerate(MODULATIONS)
}

# -----------------------------
# 3. Split each combination
# -----------------------------

for mod in MODULATIONS:

    for snr in range(0, 20, 2):

        key = f"{mod}_{snr}"

        if key not in data:
            print("Missing:", key)
            continue

        signals = data[key]
        indices = rng.permutation(len(signals))

        signals = signals[indices]

        n = len(signals)
        n_train = int(n * 0.70)
        n_val = int(n * 0.15)

        # Divide into three groups
        train = signals[:n_train]
        val = signals[n_train:n_train + n_val]
        test = signals[n_train + n_val:]

        # Store signals and their labels
        train_X.append(train)
        val_X.append(val)
        test_X.append(test)

        train_y.extend([class_to_id[mod]] * len(train))
        val_y.extend([class_to_id[mod]] * len(val))
        test_y.extend([class_to_id[mod]] * len(test))

        train_snr.extend([snr] * len(train))
        val_snr.extend([snr] * len(val))
        test_snr.extend([snr] * len(test))


# -----------------------------
# 4. Combine all combinations
# -----------------------------

X_train = np.concatenate(train_X).astype(np.float32)
X_val = np.concatenate(val_X).astype(np.float32)
X_test = np.concatenate(test_X).astype(np.float32)

y_train = np.array(train_y, dtype=np.int64)
y_val = np.array(val_y, dtype=np.int64)
y_test = np.array(test_y, dtype=np.int64)

snr_train = np.array(train_snr)
snr_val = np.array(val_snr)
snr_test = np.array(test_snr)

# -----------------------------
# 5. Save datasets
# -----------------------------

np.savez_compressed(
    OUTPUT_DIR / "train_val_test.npz",
    X_train=X_train,
    y_train=y_train,
    snr_train=snr_train,
    X_val=X_val,
    y_val=y_val,
    snr_val=snr_val,
    X_test=X_test,
    y_test=y_test,
    snr_test=snr_test
)

# -----------------------------
# 6. Display results
# -----------------------------

print("\nDataset splitting completed!")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

print("\nClass mapping:")
print(class_to_id)
