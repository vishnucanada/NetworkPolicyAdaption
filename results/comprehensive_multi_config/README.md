# Comprehensive Multi-Configuration Results

This folder contains results from testing cross-architecture distillation across **multiple system configurations** to establish statistical significance.

## Test Coverage

### Configurations Tested
1. **16-QAM, 4×12 MIMO** - Lower complexity
   - SNR points: 6, 7, 8 dB
   - 3 trials

2. **64-QAM, 8×24 MIMO** - Medium complexity
   - SNR points: 4, 5, 6, 7, 8 dB
   - 3 trials

3. **256-QAM, 8×24 MIMO** - Higher complexity
   - SNR points: 8, 10, 12 dB
   - 3 trials

### Models Tested Per Configuration
- **CNN Teacher** - Convolutional neural network baseline
- **MLP Baseline** - Multi-layer perceptron baseline
- **MLP Distilled** - MLP trained via knowledge distillation from CNN
- **MLP Frozen CNN** - MLP using CNN's learned constellation (frozen)

### Total Test Runs
- 3 configurations × 3 trials × 4 models = **36 model evaluations**
- Each with full BER and BLER measurements across all SNR points

## File

**`comprehensive_results.csv`**
- All configurations, trials, and models in one file
- Columns: Configuration, MIMO, Modulation, TX_Corr, RX_Corr, Trial, Model, SNR_Points, BER_Values, BLER_Values, Frozen_Constellation_BER

## Purpose

This comprehensive dataset enables:
1. **Statistical significance testing** across diverse configurations
2. **Generalization validation** - does distillation work across different setups?
3. **Scaling analysis** - performance vs. modulation order/MIMO size
4. **Publication-ready results** with robust statistical backing

## Comparison to Original Data

**Original data** (in parent `results/` folder):
- Single configuration: 64-QAM, 8×24 MIMO
- 5 trials for statistical testing
- Files: `all_results_raw_data.csv`, `test1_initial_5trial_BER.csv`, etc.

**This comprehensive data**:
- Multiple configurations for generalization
- 3 trials each (sufficient with multiple configs)
- Proves robustness across system parameters
