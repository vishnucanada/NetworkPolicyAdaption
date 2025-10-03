import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
import os
import yaml

load_dotenv()
RESULTS_DIR = os.environ.get('RESULTS_DIR')

# --- Load results ---
models = {}
for model in ["npa", "mimo", "baseline","mlp_distillation"]:
    file_path = os.path.join(RESULTS_DIR, f"64qam_{model}_results.yaml")
    with open(file_path, "r") as f:
        models[model] = yaml.safe_load(f)

sns.set_theme()

# --- Plot 1: BER comparison ---
plt.figure(figsize=(8, 6))
for model, data in models.items():
    snr = np.linspace(data["CONFIG"]["lower_bound"], data["CONFIG"]["upper_bound"], len(data["BER"]))
    plt.semilogy(snr, data["BER"], linewidth=2, label=model)
plt.title("BER vs SNR (Log Scale)")
plt.xlabel("Eb/N0 (dB)")
plt.ylabel("BER")
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()
#plt.savefig('visuals/ber_results.png')
plt.show()

# --- Plot 2: BLER comparison ---
plt.figure(figsize=(8, 6))
for model, data in models.items():
    snr = np.linspace(data["CONFIG"]["lower_bound"], data["CONFIG"]["upper_bound"], len(data["BLER"]))
    plt.semilogy(snr, data["BLER"], linewidth=2, label=model)
plt.title("BLER vs SNR (Log Scale)")
plt.xlabel("Eb/N0 (dB)")
plt.ylabel("BLER")
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()
#plt.savefig('visuals/bler_results.png')
plt.show()

# --- Plot 5: Heatmap (BER values) ---
snr = np.linspace(
    models["baseline"]["CONFIG"]["lower_bound"], 
    models["baseline"]["CONFIG"]["upper_bound"], 
    len(models["baseline"]["BER"])
)

df_ber = pd.DataFrame(
    {model: data["BER"] for model, data in models.items()},
    index=[f"{s:.1f}" for s in snr]
).T  # models as rows, SNR as columns

plt.figure(figsize=(10, 6))
sns.heatmap(df_ber, annot=False, cmap="viridis", cbar_kws={'label': 'BER'})
plt.title("Heatmap of BER across Models and SNR")
plt.xlabel("Eb/N0 (dB)")
plt.ylabel("Model")
plt.tight_layout()
#plt.savefig('visuals/heatmap_results.png')

plt.show()


plt.figure(figsize=(8, 6))
baseline_ber = models["baseline"]["BER"]
for model, data in models.items():
    if model != "baseline":
        ratio = np.array(baseline_ber) / np.array(data["BER"])
        plt.plot(snr, ratio, label=f"{model} vs baseline")
plt.title("Relative BER Improvement over Baseline")
plt.xlabel("Eb/N0 (dB)")
plt.ylabel("BER Improvement Factor")
plt.legend()
plt.grid(True)
#plt.savefig('visuals/relative_improvement_results.png')

plt.show()


# --- 1. Throughput vs SNR ---
coding_rate = 0.75  # assume a coding rate (adjust as needed)
plt.figure(figsize=(8,6))
for model, data in models.items():
    snr = np.linspace(data["CONFIG"]["lower_bound"], data["CONFIG"]["upper_bound"], len(data["BER"]))
    throughput = (1 - np.array(data["BLER"])) * data["CONFIG"]["num_bits_per_symbol"] * coding_rate
    plt.plot(snr, throughput, linewidth=2, label=model)
plt.title("Throughput vs SNR")
plt.xlabel("Eb/N0 (dB)")
plt.ylabel("Throughput (bits/symbol)")
plt.grid(True)
plt.legend()
plt.tight_layout()
#plt.savefig('visuals/throughput_results.png')
plt.show()


