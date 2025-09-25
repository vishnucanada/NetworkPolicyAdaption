import seaborn as sns
import matplotlib.pyplot as plt
from dotenv import load_dotenv
import yaml
import os
import numpy as np

load_dotenv()
RESULTS_DIR = os.environ.get('RESULTS_DIR')


def plot_qam(name=None):
    models = ['baseline', 'mimo', 'npa']
    results = {}
    
    for model in models:
        with open(f'{RESULTS_DIR}/{name}_{model}_results.yaml','r') as file:
            results[model] = yaml.safe_load(file)

    plt.figure(figsize=(8,6))

    for model in models:
        data = results[model]
        
        # Extract BER list
        ber = data.get("BER", [])
        
        # Get config for SNR range
        config = data.get("CONFIG", {})
        lb = config.get("lower_bound", 0.0)
        ub = config.get("upper_bound", len(ber)-1)
        
        # Reconstruct SNR values
        snr = np.linspace(lb, ub, len(ber))
        
        plt.semilogy(snr, ber, marker='o', label=model)

    plt.title(f"{name.upper()} Performance (BER)")
    plt.xlabel("Eb/N0 (dB)")
    plt.ylabel("BER")
    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()
    plt.show()


qam = ['16qam', '64qam', '256qam']
sns.set_theme()
for modulation in qam:
    plot_qam(modulation)
