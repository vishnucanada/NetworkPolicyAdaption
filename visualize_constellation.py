import os
import yaml
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv

import tensorflow as tf
from sionna.phy.mapping import Constellation
from network_policy_adaption import MIMO_Fixed  # adjust import if needed

# --- Load environment ---
load_dotenv()
RESULTS_DIR = os.environ.get("RESULTS_DIR")
CONFIG_PATH = os.environ.get("CONFIG_DIR")

MODULATION = "64qam"
config_path = os.path.join(CONFIG_PATH, f"{MODULATION}.yaml")

# Load config
with open(config_path, "r") as f:
    config = yaml.safe_load(f)

MODEL_DIR = config["model_dir"]

# Load trained model
model_test = MIMO_Fixed(config=config, training=False)
model_test.load_weights(MODEL_DIR)

# Get constellation points
learned_points = model_test.constellation_layer.points.numpy()
qam_points = Constellation("qam", config["num_bits_per_symbol"]).points.numpy()

# --- Seaborn theme ---
sns.set_theme(style="whitegrid")

plt.figure(figsize=(8, 8))
plt.scatter(np.real(qam_points), np.imag(qam_points), c="#1F77B4", marker="o", s=80, label="Standard QAM")
plt.scatter(np.real(learned_points), np.imag(learned_points), c="#FFAE42", marker="o", s=80, label="Learned")

plt.axhline(0, color="gray", linewidth=0.8)
plt.axvline(0, color="gray", linewidth=0.8)
plt.title(f"Learned vs Standard {MODULATION.upper()} Constellation", fontsize=14)
plt.xlabel("In-phase (I)", fontsize=12)
plt.ylabel("Quadrature (Q)", fontsize=12)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.6)
plt.gca().set_aspect("equal", adjustable="box")
plt.tight_layout()
plt.savefig("visuals/constellation_comparison_contrast.png", dpi=300)
plt.show()
