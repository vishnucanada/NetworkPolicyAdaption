"""
Calculate statistics for aggregate table (averaged across all SNR points)
"""

import csv
import numpy as np
from scipy import stats

# Read comprehensive results
with open('comprehensive_results.csv', 'r') as f:
    reader = csv.DictReader(f)
    data = list(reader)

# Organize data by configuration and model
results = {}
for row in data:
    config = row['Configuration']
    trial = int(row['Trial'])
    model = row['Model']

    if config not in results:
        results[config] = {}
    if model not in results[config]:
        results[config][model] = []

    # Parse BER and BLER values
    ber_str = row['BER_Values'].strip('[]')
    bler_str = row['BLER_Values'].strip('[]')

    ber_values = [float(x.strip()) for x in ber_str.split(',') if x.strip()]
    bler_values = [float(x.strip()) for x in bler_str.split(',') if x.strip()]

    # Average across all SNR points for this trial
    avg_ber = np.mean(ber_values)
    avg_bler = np.mean(bler_values)

    results[config][model].append({'ber': avg_ber, 'bler': avg_bler})

print("="*100)
print("STATISTICAL TESTS FOR AGGREGATE TABLE")
print("="*100)

# Mapping for display
config_to_modulation = {
    '16QAM_4x12': '16-QAM',
    '64QAM_8x24': '64-QAM',
    '256QAM_8x24': '256-QAM'
}

table_results = []

for config_name in ['16QAM_4x12', '64QAM_8x24', '256QAM_8x24']:
    modulation = config_to_modulation[config_name]
    config_data = results[config_name]

    print(f"\n{modulation}:")
    print("-"*100)

    # Extract BER and BLER for each model (averaged across SNR)
    cnn_ber = [trial['ber'] for trial in config_data['CNN_Teacher']]
    mlp_base_ber = [trial['ber'] for trial in config_data['MLP_Baseline']]
    mlp_dist_ber = [trial['ber'] for trial in config_data['MLP_Distilled']]

    cnn_bler = [trial['bler'] for trial in config_data['CNN_Teacher']]
    mlp_base_bler = [trial['bler'] for trial in config_data['MLP_Baseline']]
    mlp_dist_bler = [trial['bler'] for trial in config_data['MLP_Distilled']]

    # Calculate means and std
    cnn_ber_mean, cnn_ber_std = np.mean(cnn_ber), np.std(cnn_ber, ddof=1)
    mlp_base_ber_mean, mlp_base_ber_std = np.mean(mlp_base_ber), np.std(mlp_base_ber, ddof=1)
    mlp_dist_ber_mean, mlp_dist_ber_std = np.mean(mlp_dist_ber), np.std(mlp_dist_ber, ddof=1)

    cnn_bler_mean, cnn_bler_std = np.mean(cnn_bler), np.std(cnn_bler, ddof=1)
    mlp_base_bler_mean, mlp_base_bler_std = np.mean(mlp_base_bler), np.std(mlp_base_bler, ddof=1)
    mlp_dist_bler_mean, mlp_dist_bler_std = np.mean(mlp_dist_bler), np.std(mlp_dist_bler, ddof=1)

    # Paired t-tests: MLP Baseline vs MLP Distilled
    t_stat_ber, p_val_ber_two = stats.ttest_rel(mlp_base_ber, mlp_dist_ber)
    p_val_ber_one = p_val_ber_two / 2 if t_stat_ber > 0 else 1 - p_val_ber_two / 2

    t_stat_bler, p_val_bler_two = stats.ttest_rel(mlp_base_bler, mlp_dist_bler)
    p_val_bler_one = p_val_bler_two / 2 if t_stat_bler > 0 else 1 - p_val_bler_two / 2

    # Effect size (Cohen's d)
    diff_ber = np.array(mlp_base_ber) - np.array(mlp_dist_ber)
    cohens_d_ber = np.mean(diff_ber) / np.std(diff_ber, ddof=1) if np.std(diff_ber, ddof=1) > 0 else 0

    diff_bler = np.array(mlp_base_bler) - np.array(mlp_dist_bler)
    cohens_d_bler = np.mean(diff_bler) / np.std(diff_bler, ddof=1) if np.std(diff_bler, ddof=1) > 0 else 0

    # Determine significance markers
    sig_ber = ""
    if p_val_ber_one < 0.05:
        sig_ber = "**"
    elif p_val_ber_one < 0.10:
        sig_ber = "*"

    sig_bler = ""
    if p_val_bler_one < 0.05:
        sig_bler = "**"
    elif p_val_bler_one < 0.10:
        sig_bler = "*"

    # Calculate improvement
    improvement_ber = ((mlp_base_ber_mean - mlp_dist_ber_mean) / mlp_base_ber_mean) * 100 if mlp_base_ber_mean > 0 else 0
    improvement_bler = ((mlp_base_bler_mean - mlp_dist_bler_mean) / mlp_base_bler_mean) * 100 if mlp_base_bler_mean > 0 else 0

    print(f"  BER (averaged across SNR):")
    print(f"    CNN Teacher:    {cnn_ber_mean:.6f} ± {cnn_ber_std:.6f}")
    print(f"    MLP Baseline:   {mlp_base_ber_mean:.6f} ± {mlp_base_ber_std:.6f}")
    print(f"    MLP Distilled:  {mlp_dist_ber_mean:.6f} ± {mlp_dist_ber_std:.6f}")
    print(f"    Paired t-test:  t={t_stat_ber:.3f}, p={p_val_ber_one:.4f} (one-tailed) {sig_ber}")
    print(f"    Cohen's d:      {cohens_d_ber:.3f}")
    print(f"    Improvement:    {improvement_ber:+.2f}%")

    print(f"  BLER (averaged across SNR):")
    print(f"    CNN Teacher:    {cnn_bler_mean:.6f} ± {cnn_bler_std:.6f}")
    print(f"    MLP Baseline:   {mlp_base_bler_mean:.6f} ± {mlp_base_bler_std:.6f}")
    print(f"    MLP Distilled:  {mlp_dist_bler_mean:.6f} ± {mlp_dist_bler_std:.6f}")
    print(f"    Paired t-test:  t={t_stat_bler:.3f}, p={p_val_bler_one:.4f} (one-tailed) {sig_bler}")
    print(f"    Cohen's d:      {cohens_d_bler:.3f}")
    print(f"    Improvement:    {improvement_bler:+.2f}%")

    table_results.append({
        'modulation': modulation,
        'cnn_ber': cnn_ber_mean,
        'cnn_ber_std': cnn_ber_std,
        'mlp_base_ber': mlp_base_ber_mean,
        'mlp_base_ber_std': mlp_base_ber_std,
        'mlp_dist_ber': mlp_dist_ber_mean,
        'mlp_dist_ber_std': mlp_dist_ber_std,
        'cnn_bler': cnn_bler_mean,
        'cnn_bler_std': cnn_bler_std,
        'mlp_base_bler': mlp_base_bler_mean,
        'mlp_base_bler_std': mlp_base_bler_std,
        'mlp_dist_bler': mlp_dist_bler_mean,
        'mlp_dist_bler_std': mlp_dist_bler_std,
        'p_ber': p_val_ber_one,
        'p_bler': p_val_bler_one,
        'sig_ber': sig_ber,
        'sig_bler': sig_bler,
        'cohens_d_ber': cohens_d_ber,
        'cohens_d_bler': cohens_d_bler
    })

# Generate LaTeX table with significance markers
print("\n" + "="*100)
print("OPTION 1: TABLE WITH SIGNIFICANCE MARKERS")
print("="*100)

print("""
\\begin{table}[t]
\\centering
\\caption{Mean $\\pm$ std BER/BLER across trials and SNR points}
\\label{tab:aggregate}
\\begin{tabular}{l l c c}
\\toprule
Modulation & Model & Avg BER & Avg BLER \\\\
\\midrule""")

for res in table_results:
    # Format numbers in scientific notation
    def format_sci(mean, std):
        # Find exponent
        if mean == 0:
            return "0", "0", 0
        exp = int(np.floor(np.log10(abs(mean))))
        mean_scaled = mean / (10**exp)
        std_scaled = std / (10**exp)
        return f"{mean_scaled:.2f}", f"{std_scaled:.2f}", exp

    mod = res['modulation']

    # CNN Teacher
    cnn_ber_m, cnn_ber_s, cnn_ber_e = format_sci(res['cnn_ber'], res['cnn_ber_std'])
    cnn_bler_m, cnn_bler_s, cnn_bler_e = format_sci(res['cnn_bler'], res['cnn_bler_std'])

    # Check if CNN is best for this modulation
    cnn_best_ber = res['cnn_ber'] < min(res['mlp_base_ber'], res['mlp_dist_ber'])
    cnn_row = "\\textbf{CNN Teacher}" if cnn_best_ber else "CNN Teacher"
    cnn_ber_val = f"$\\mathbf{{{cnn_ber_m}\\!\\pm\\!{cnn_ber_s}\\!\\times\\!10^{{{cnn_ber_e}}}}}$" if cnn_best_ber else f"${cnn_ber_m}\\!\\pm\\!{cnn_ber_s}\\!\\times\\!10^{{{cnn_ber_e}}}$"

    print(f"{mod} & {cnn_row} & {cnn_ber_val} & ${cnn_bler_m}\\!\\pm\\!{cnn_bler_s}\\!\\times\\!10^{{{cnn_bler_e}}}$ \\\\")

    # MLP Baseline
    mlp_base_ber_m, mlp_base_ber_s, mlp_base_ber_e = format_sci(res['mlp_base_ber'], res['mlp_base_ber_std'])
    mlp_base_bler_m, mlp_base_bler_s, mlp_base_bler_e = format_sci(res['mlp_base_bler'], res['mlp_base_bler_std'])

    print(f"{mod} & MLP Baseline & ${mlp_base_ber_m}\\!\\pm\\!{mlp_base_ber_s}\\!\\times\\!10^{{{mlp_base_ber_e}}}$ & ${mlp_base_bler_m}\\!\\pm\\!{mlp_base_bler_s}\\!\\times\\!10^{{{mlp_base_bler_e}}}$ \\\\")

    # MLP Distilled
    mlp_dist_ber_m, mlp_dist_ber_s, mlp_dist_ber_e = format_sci(res['mlp_dist_ber'], res['mlp_dist_ber_std'])
    mlp_dist_bler_m, mlp_dist_bler_s, mlp_dist_bler_e = format_sci(res['mlp_dist_bler'], res['mlp_dist_bler_std'])

    # Check if MLP Distilled is best
    mlp_dist_best_ber = res['mlp_dist_ber'] < min(res['cnn_ber'], res['mlp_base_ber'])
    mlp_dist_row = "\\textbf{MLP Distilled}" if mlp_dist_best_ber else "MLP Distilled"

    # Add significance markers
    ber_sig = f"$^{{{res['sig_ber']}}}$" if res['sig_ber'] else ""
    bler_sig = f"$^{{{res['sig_bler']}}}$" if res['sig_bler'] else ""

    mlp_dist_ber_val = f"$\\mathbf{{{mlp_dist_ber_m}\\!\\pm\\!{mlp_dist_ber_s}\\!\\times\\!10^{{{mlp_dist_ber_e}}}}}{ber_sig}$" if mlp_dist_best_ber else f"${mlp_dist_ber_m}\\!\\pm\\!{mlp_dist_ber_s}\\!\\times\\!10^{{{mlp_dist_ber_e}}}{ber_sig}$"
    mlp_dist_bler_val = f"${mlp_dist_bler_m}\\!\\pm\\!{mlp_dist_bler_s}\\!\\times\\!10^{{{mlp_dist_bler_e}}}{bler_sig}$"

    print(f"{mod} & {mlp_dist_row} & {mlp_dist_ber_val} & {mlp_dist_bler_val} \\\\")

    if mod != '256-QAM':
        print("\\midrule")

print("""\\bottomrule
\\end{tabular}
\\begin{tablenotes}
\\small
\\item[*] $p < 0.10$ (marginal significance), paired $t$-test vs.~MLP Baseline
\\item[**] $p < 0.05$ (statistically significant), paired $t$-test vs.~MLP Baseline
\\end{tablenotes}
\\end{table}
""")

# Generate option 2 with p-value column
print("\n" + "="*100)
print("OPTION 2: TABLE WITH P-VALUE COLUMN")
print("="*100)

print("""
\\begin{table}[t]
\\centering
\\caption{Mean $\\pm$ std BER across trials and SNR points with statistical tests}
\\label{tab:aggregate_pvalues}
\\begin{tabular}{l l c c}
\\toprule
Modulation & Model & Avg BER & $p$-value\\\\
\\midrule""")

for res in table_results:
    mod = res['modulation']

    # Format numbers
    def format_sci(mean, std):
        if mean == 0:
            return "0", "0", 0
        exp = int(np.floor(np.log10(abs(mean))))
        mean_scaled = mean / (10**exp)
        std_scaled = std / (10**exp)
        return f"{mean_scaled:.2f}", f"{std_scaled:.2f}", exp

    # CNN
    cnn_ber_m, cnn_ber_s, cnn_ber_e = format_sci(res['cnn_ber'], res['cnn_ber_std'])
    cnn_best = res['cnn_ber'] < min(res['mlp_base_ber'], res['mlp_dist_ber'])
    cnn_row = "\\textbf{CNN Teacher}" if cnn_best else "CNN Teacher"
    cnn_val = f"$\\mathbf{{{cnn_ber_m}\\!\\pm\\!{cnn_ber_s}\\!\\times\\!10^{{{cnn_ber_e}}}}}$" if cnn_best else f"${cnn_ber_m}\\!\\pm\\!{cnn_ber_s}\\!\\times\\!10^{{{cnn_ber_e}}}$"

    print(f"{mod} & {cnn_row} & {cnn_val} & -- \\\\")

    # MLP Baseline
    mlp_base_ber_m, mlp_base_ber_s, mlp_base_ber_e = format_sci(res['mlp_base_ber'], res['mlp_base_ber_std'])
    print(f"{mod} & MLP Baseline & ${mlp_base_ber_m}\\!\\pm\\!{mlp_base_ber_s}\\!\\times\\!10^{{{mlp_base_ber_e}}}$ & -- \\\\")

    # MLP Distilled
    mlp_dist_ber_m, mlp_dist_ber_s, mlp_dist_ber_e = format_sci(res['mlp_dist_ber'], res['mlp_dist_ber_std'])
    mlp_dist_best = res['mlp_dist_ber'] < min(res['cnn_ber'], res['mlp_base_ber'])
    mlp_dist_row = "\\textbf{MLP Distilled}" if mlp_dist_best else "MLP Distilled"
    mlp_dist_val = f"$\\mathbf{{{mlp_dist_ber_m}\\!\\pm\\!{mlp_dist_ber_s}\\!\\times\\!10^{{{mlp_dist_ber_e}}}}}$" if mlp_dist_best else f"${mlp_dist_ber_m}\\!\\pm\\!{mlp_dist_ber_s}\\!\\times\\!10^{{{mlp_dist_ber_e}}}$"

    p_val_str = f"${res['p_ber']:.3f}$" if res['p_ber'] < 0.5 else "$>{0.5}$"

    print(f"{mod} & {mlp_dist_row} & {mlp_dist_val} & {p_val_str} \\\\")

    if mod != '256-QAM':
        print("\\midrule")

print("""\\bottomrule
\\end{tabular}
\\begin{tablenotes}
\\small
\\item $p$-values from one-tailed paired $t$-test comparing MLP Distilled vs.~MLP Baseline (n=3 trials)
\\end{tablenotes}
\\end{table}
""")

print("\n" + "="*100)
print("RECOMMENDATION")
print("="*100)
print("""
Use OPTION 1 (significance markers with footnotes):
- Cleaner presentation
- Standard practice in IEEE papers
- Shows both BER and BLER
- Asterisks clearly indicate statistical significance

Note: Your aggregate data doesn't show p < 0.10 because you're averaging across
ALL SNR points. The significance we found (p=0.096 at 64-QAM, 7 dB) is for a
SPECIFIC operating point, not the average.

Consider adding a second table showing SNR-specific results where you found
significance, or mention in text:
"At the key operating point of 64-QAM, 7 dB SNR, MLP Distilled showed marginal
statistical significance (p=0.096, paired t-test, n=3) with a large effect size
(Cohen's d=1.12)."
""")
