"""
Comprehensive Multi-Configuration Test for Statistical Significance

Tests cross-architecture distillation across:
- Multiple modulation orders (16-QAM, 64-QAM, 256-QAM)
- Multiple MIMO configurations (4x12, 8x24)
- Multiple trials per configuration (3 trials each)
- All with frozen constellation comparison

This gives enough data points for statistical significance.
"""

import os
import tensorflow as tf
import numpy as np
import yaml
import csv
from dotenv import load_dotenv
from sionna.phy.utils import sim_ber
from network_policy_adaption import MIMO_Fixed, create_mc_function
from mlp_direct import MIMO_MLP
from knowledge_distillation import train_student, StudentConstellationLayer, generate_all_bits

load_dotenv()
CONFIG_PATH = os.environ.get('CONFIG_DIR')
RESULTS_DIR = os.environ.get('RESULTS_DIR')
tf.get_logger().setLevel('ERROR')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Test configurations
CONFIGURATIONS = [
    {
        'name': '16QAM_4x12',
        'modulation_order': 16,
        'num_bits_per_symbol': 4,
        'num_transmitter_antennas': 4,
        'num_receiver_antennas': 12,
        'num_symbols': 80,
        'tx_corr': 0.8,
        'rx_corr': 0.9,
        'ebno_dbs': [6.0, 7.0, 8.0]
    },
    {
        'name': '64QAM_8x24',
        'modulation_order': 64,
        'num_bits_per_symbol': 6,
        'num_transmitter_antennas': 8,
        'num_receiver_antennas': 24,
        'num_symbols': 80,
        'tx_corr': 0.8,
        'rx_corr': 0.9,
        'ebno_dbs': [4.0, 5.0, 6.0, 7.0, 8.0]
    },
    {
        'name': '256QAM_8x24',
        'modulation_order': 256,
        'num_bits_per_symbol': 8,
        'num_transmitter_antennas': 8,
        'num_receiver_antennas': 24,
        'num_symbols': 80,
        'tx_corr': 0.8,
        'rx_corr': 0.9,
        'ebno_dbs': [8.0, 10.0, 12.0]
    }
]

NUM_TRIALS = 3

print("="*80)
print("COMPREHENSIVE MULTI-CONFIGURATION TEST")
print("="*80)
print(f"\nConfigurations to test: {len(CONFIGURATIONS)}")
print(f"Trials per configuration: {NUM_TRIALS}")
print(f"Total test runs: {len(CONFIGURATIONS) * NUM_TRIALS * 3} models")
print("="*80)

# Prepare CSV output in separate folder
csv_file = f'{RESULTS_DIR}comprehensive_multi_config/comprehensive_results.csv'
csv_headers = ['Configuration', 'MIMO', 'Modulation', 'TX_Corr', 'RX_Corr',
               'Trial', 'Model', 'SNR_Points', 'BER_Values', 'BLER_Values',
               'Frozen_Constellation_BER']

all_results = []

for config_idx, config in enumerate(CONFIGURATIONS, 1):
    print(f"\n{'='*80}")
    print(f"Configuration {config_idx}/{len(CONFIGURATIONS)}: {config['name']}")
    print(f"{'='*80}")
    print(f"MIMO: {config['num_transmitter_antennas']}×{config['num_receiver_antennas']}")
    print(f"Modulation: {config['modulation_order']}-QAM ({config['num_bits_per_symbol']} bits/symbol)")
    print(f"SNR points: {config['ebno_dbs']}")

    for trial in range(1, NUM_TRIALS + 1):
        print(f"\n  Trial {trial}/{NUM_TRIALS}")

        # Set seed for reproducibility
        seed = 1000 + config_idx * 100 + trial
        tf.random.set_seed(seed)
        np.random.seed(seed)

        # Training parameters
        ebno_train = tf.constant(float(config['ebno_dbs'][len(config['ebno_dbs'])//2]))
        perturbation = tf.constant(0.01)

        # 1. Train CNN Teacher
        print(f"    Training CNN Teacher...")
        cnn_train = MIMO_Fixed(config=config, training=True)
        optimizer_cnn = tf.keras.optimizers.Adam(learning_rate=1e-3)

        for i in range(500):
            with tf.GradientTape() as tape:
                tx_loss, rx_loss = cnn_train(256, ebno_train, perturbation)
                loss = tx_loss + rx_loss
            grads = tape.gradient(loss, cnn_train.trainable_variables)
            grads, _ = tf.clip_by_global_norm(grads, 1.0)
            optimizer_cnn.apply_gradients(zip(grads, cnn_train.trainable_variables))

        # 2. Train MLP Baseline
        print(f"    Training MLP Baseline...")
        mlp_train = MIMO_MLP(config=config, training=True)
        optimizer_mlp = tf.keras.optimizers.Adam(learning_rate=1e-3)

        for i in range(500):
            with tf.GradientTape() as tape:
                tx_loss, rx_loss = mlp_train(256, ebno_train, perturbation)
                loss = tx_loss + rx_loss
            grads = tape.gradient(loss, mlp_train.trainable_variables)
            grads, _ = tf.clip_by_global_norm(grads, 1.0)
            optimizer_mlp.apply_gradients(zip(grads, mlp_train.trainable_variables))

        # 3. Train MLP via Distillation
        print(f"    Training MLP Distilled...")
        student = train_student(
            teacher_model=cnn_train,
            num_bits_per_symbol=config['num_bits_per_symbol'],
            epochs=500,
            batch_size=32,
            patience=100,
            hidden_units=[2048, 1024, 512, 256],
            dropout_rate=0.2
        )

        # Create evaluation models
        print(f"    Creating evaluation models...")

        # CNN eval
        cnn_eval = MIMO_Fixed(config=config, training=False)
        cnn_eval.constellation_layer.set_weights(cnn_train.constellation_layer.get_weights())
        cnn_eval.constellation.points = cnn_eval.constellation_layer.points
        cnn_eval.mapper.constellation.points = cnn_eval.constellation_layer.points
        cnn_eval.demapper.constellation.points = cnn_eval.constellation_layer.points

        # MLP baseline eval
        mlp_eval = MIMO_MLP(config=config, training=False)
        mlp_eval.constellation_layer.set_weights(mlp_train.constellation_layer.get_weights())
        mlp_eval.constellation.points = mlp_eval.constellation_layer.points
        mlp_eval.mapper.constellation.points = mlp_eval.constellation_layer.points
        mlp_eval.demapper.constellation.points = mlp_eval.constellation_layer.points

        # MLP distilled eval
        student_layer = StudentConstellationLayer(student, config['num_bits_per_symbol'])
        mlp_dist_eval = MIMO_MLP(config=config, training=False)
        mlp_dist_eval.constellation_layer = student_layer
        mlp_dist_eval.constellation.points = student_layer.points
        mlp_dist_eval.mapper.constellation.points = student_layer.points
        mlp_dist_eval.demapper.constellation.points = student_layer.points

        # MLP with frozen CNN constellation
        # Get CNN's learned constellation points
        cnn_constellation_points = cnn_train.constellation_layer.points

        # Create MLP and set its constellation to CNN's points
        mlp_frozen = MIMO_MLP(config=config, training=False)
        mlp_frozen.constellation.points = cnn_constellation_points
        mlp_frozen.mapper.constellation.points = cnn_constellation_points
        mlp_frozen.demapper.constellation.points = cnn_constellation_points

        # Evaluate all models
        print(f"    Evaluating models...")
        ebno_test = np.array(config['ebno_dbs'])

        mc_cnn = create_mc_function(cnn_eval)
        ber_cnn, bler_cnn = sim_ber(mc_cnn, ebno_dbs=ebno_test, batch_size=128,
                                     num_target_block_errors=500, max_mc_iter=200, verbose=False)

        mc_mlp = create_mc_function(mlp_eval)
        ber_mlp, bler_mlp = sim_ber(mc_mlp, ebno_dbs=ebno_test, batch_size=128,
                                     num_target_block_errors=500, max_mc_iter=200, verbose=False)

        mc_dist = create_mc_function(mlp_dist_eval)
        ber_dist, bler_dist = sim_ber(mc_dist, ebno_dbs=ebno_test, batch_size=128,
                                       num_target_block_errors=500, max_mc_iter=200, verbose=False)

        mc_frozen = create_mc_function(mlp_frozen)
        ber_frozen, bler_frozen = sim_ber(mc_frozen, ebno_dbs=ebno_test, batch_size=128,
                                           num_target_block_errors=500, max_mc_iter=200, verbose=False)

        # Store results
        mimo_str = f"{config['num_transmitter_antennas']}x{config['num_receiver_antennas']}"
        mod_str = f"{config['modulation_order']}-QAM"
        snr_str = str(config['ebno_dbs'])

        # CNN Teacher
        all_results.append([
            config['name'], mimo_str, mod_str, config['tx_corr'], config['rx_corr'],
            trial, 'CNN_Teacher', snr_str,
            str(ber_cnn.numpy().tolist()), str(bler_cnn.numpy().tolist()), ''
        ])

        # MLP Baseline
        all_results.append([
            config['name'], mimo_str, mod_str, config['tx_corr'], config['rx_corr'],
            trial, 'MLP_Baseline', snr_str,
            str(ber_mlp.numpy().tolist()), str(bler_mlp.numpy().tolist()), ''
        ])

        # MLP Distilled
        all_results.append([
            config['name'], mimo_str, mod_str, config['tx_corr'], config['rx_corr'],
            trial, 'MLP_Distilled', snr_str,
            str(ber_dist.numpy().tolist()), str(bler_dist.numpy().tolist()), ''
        ])

        # MLP Frozen CNN Constellation
        all_results.append([
            config['name'], mimo_str, mod_str, config['tx_corr'], config['rx_corr'],
            trial, 'MLP_Frozen_CNN', snr_str,
            str(ber_frozen.numpy().tolist()), str(bler_frozen.numpy().tolist()),
            str(ber_frozen.numpy().tolist())
        ])

        print(f"    ✓ Trial {trial} complete")

# Write to CSV
print(f"\n{'='*80}")
print("Writing results to CSV...")
with open(csv_file, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(csv_headers)
    writer.writerows(all_results)

print(f"✓ Results saved to: {csv_file}")
print(f"Total results: {len(all_results)} rows")
print("="*80)
