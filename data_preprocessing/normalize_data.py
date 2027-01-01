
import numpy as np
from pathlib import Path

# File locations
DATA_PATH = Path("processed_data/train_val_test.npz")
OUTPUT_DIR = Path("processed_data")
OUTPUT_DIR.mkdir(exist_ok=True)

# Load the training, validation and testing data
data = np.load(DATA_PATH)

X_train = data["X_train"]
X_val = data["X_val"]
X_test = data["X_test"]

y_train = data["y_train"]
y_val = data["y_val"]
y_test = data["y_test"]

snr_train = data["snr_train"]
snr_val = data["snr_val"]
snr_test = data["snr_test"]


# ------------------------------------------------
# GLOBAL CHANNEL-WISE STANDARDIZATION
# ------------------------------------------------

# We are using Global Channel-wise Standardization.
# Global means we calculate values using ALL training
# signals and all their time samples together.
#
# Channel-wise means we calculate separate values
# for I and Q channels.
#
# We calculate these values using training data only.
# This way, validation and testing data don't affect
# our normalization process.

mean = X_train.mean(axis=(0, 2), keepdims=True)
std = X_train.std(axis=(0, 2), keepdims=True)

# Just in case standard deviation is zero,
# we avoid dividing by zero.
std = np.maximum(std, 1e-8)


# ------------------------------------------------
# APPLY THE SAME NORMALIZATION TO ALL THREE GROUPS
# ------------------------------------------------

# We use the same I and Q mean and standard deviation
# for training, validation and testing data.
#
# We don't calculate separate values for each group.

X_train_norm = (X_train - mean) / std
X_val_norm = (X_val - mean) / std
X_test_norm = (X_test - mean) / std


# ------------------------------------------------
# SAVE THE NORMALIZED DATA
# ------------------------------------------------

# We save normalized signals along with their labels
# and SNR values. We also save mean and std because
# we will need the same values when new signals
# come into our model later.

np.savez_compressed(
    OUTPUT_DIR / "normalized_data.npz",

    X_train_norm=X_train_norm.astype(np.float32),
    X_val_norm=X_val_norm.astype(np.float32),
    X_test_norm=X_test_norm.astype(np.float32),

    y_train=y_train,
    y_val=y_val,
    y_test=y_test,

    snr_train=snr_train,
    snr_val=snr_val,
    snr_test=snr_test,

    mean=mean.flatten(),
    std=std.flatten()
)


# ------------------------------------------------
# CHECK IF NORMALIZATION WORKED
# ------------------------------------------------

print("Normalization completed!")

print("\nDataset shapes:")
print("Training:", X_train_norm.shape)
print("Validation:", X_val_norm.shape)
print("Testing:", X_test_norm.shape)

# Training data should now have approximately
# 0 mean and 1 standard deviation for both I and Q.

print("\nTraining mean:", X_train_norm.mean(axis=(0, 2)))
print("Training std:", X_train_norm.std(axis=(0, 2)))

print("\nSaved file: processed_data/normalized_data.npz")
