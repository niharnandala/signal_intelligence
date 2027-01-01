
import pickle
import numpy as np
from pathlib import Path

# File locations
DATA_PATH = Path("data/RML2016.10a_dict_optimized.pkl")
OUTPUT_DIR = Path("processed_data")
OUTPUT_DIR.mkdir(exist_ok=True)

# Load original dataset
with open(DATA_PATH, "rb") as f:
    data = pickle.load(f, encoding="latin1")

# Separate positive and negative SNR
positive_snr_data = {}
negative_snr_data = {}

for (modulation, snr), signals in data.items():

    if snr >= 0:
        positive_snr_data[(modulation, snr)] = signals

    else:
        negative_snr_data[(modulation, snr)] = signals

# Save both datasets
np.savez_compressed(
    OUTPUT_DIR / "positive_snr.npz",
    **{
        f"{mod}_{snr}": signals
        for (mod, snr), signals in positive_snr_data.items()
    }
)

np.savez_compressed(
    OUTPUT_DIR / "negative_snr.npz",
    **{
        f"{mod}_{snr}": signals
        for (mod, snr), signals in negative_snr_data.items()
    }
)

# Display results
print("Positive SNR combinations:", len(positive_snr_data))
print("Negative SNR combinations:", len(negative_snr_data))

print("\nPositive SNR signals:",
      sum(len(x) for x in positive_snr_data.values()))

print("Negative SNR signals:",
      sum(len(x) for x in negative_snr_data.values()))

print("\nFiles saved successfully!")
