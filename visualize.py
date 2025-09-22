import matplotlib.pyplot as plt
import yaml
import os
from dotenv import load_dotenv

# Load env
load_dotenv()
RESULTS_DIR = os.environ.get('RESULTS_DIR')

modulations = ['16qam','64qam','256qam']
models = ['npa','mimo']
ending = 'results.yaml'

# Colors for clarity
colors = {
    "npa": "#1f77b4",   # blue
    "mimo": "#d62728"   # red
}

fig, axes = plt.subplots(len(modulations), 1, figsize=(14, 12), sharex=True)

for i, modulation in enumerate(modulations):
    ax = axes[i]
    
    for model in models:
        filename = f"{modulation}_{model}_{ending}"
        filepath = os.path.join(RESULTS_DIR, filename)
        
        if not os.path.exists(filepath):
            print(f"Skipping {filepath}, not found.")
            continue
        
        # Load YAML
        with open(filepath, "r") as f:
            results = yaml.safe_load(f)
        
        bler = results.get("BLER", [])
        
        # Plot BLER only
        ax.semilogy(
            bler,
            marker='o' if model == "npa" else 's',
            markersize=6,
            linewidth=2.5,
            color=colors[model],
            label=f"{model.upper()} BLER"
        )
    
    ax.set_title(f"{modulation.upper()}", fontsize=18, weight="bold")
    ax.set_ylabel("BLER", fontsize=14)
    ax.grid(True, which="both", linestyle="--", linewidth=0.7, alpha=0.7)
    ax.tick_params(axis="both", labelsize=12)
    ax.legend(fontsize=13, loc="best")

axes[-1].set_xlabel("SNR Index", fontsize=14)

plt.suptitle("BLER vs SNR for NPA vs MIMO", fontsize=22, weight="bold", y=0.92)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('results.png')
plt.show()
