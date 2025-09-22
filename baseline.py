import os
import tensorflow as tf
import numpy as np
import time
import matplotlib.pyplot as plt
from dotenv import load_dotenv
import yaml
import sionna
from sionna.phy import Block
from sionna.phy.utils import ebnodb2no, compute_ser, compute_ber, PlotBER, sim_ber
from sionna.phy.utils import count_errors, count_block_errors, hard_decisions
from sionna.phy.channel import FlatFadingChannel, KroneckerModel
from sionna.phy.channel.utils import exp_corr_mat
from sionna.phy.mimo import lmmse_equalizer
from sionna.phy.mapping import Mapper, Demapper, BinarySource, Constellation
from sionna.phy.fec.ldpc.encoding import LDPC5GEncoder
from sionna.phy.fec.ldpc.decoding import LDPC5GDecoder

load_dotenv()

CONFIG_PATH = os.environ.get('CONFIG_DIR')
RESULTS_DIR = os.environ.get('RESULTS_DIR')

tf.random.set_seed(42)
np.random.seed(42)
class MIMO_Baseline(tf.keras.Model):
    """Baseline fixed QAM constellation with LDPC coding and LMMSE equalizer."""

    def __init__(self, config):
        super().__init__()
        self.num_bits_per_symbol = config['num_bits_per_symbol']
        self.num_transmitter_antennas = config['num_transmitter_antennas']
        self.num_receiver_antennas = config['num_receiver_antennas']
        self.num_symbols = config['num_symbols']
        self.tx_corr = config['tx_corr']
        self.rx_corr = config['rx_corr']

        self.codeword_length_bits = (
            self.num_transmitter_antennas * self.num_symbols * self.num_bits_per_symbol
        )
        self.information_bits = self.codeword_length_bits // 2
        self.code_rate = self.information_bits / self.codeword_length_bits

        # Source + FEC
        self.binary_source = BinarySource()
        self.encoder = LDPC5GEncoder(n=self.codeword_length_bits, k=self.information_bits)
        self.decoder = LDPC5GDecoder(self.encoder, hard_out=True)

        # Fixed constellation (e.g. QAM)
        self.constellation = Constellation("qam", self.num_bits_per_symbol, normalize=True, center=True)
        self.mapper = Mapper(constellation=self.constellation)
        self.demapper = Demapper("app", constellation=self.constellation)

        # Channel setup
        r_tx = exp_corr_mat(self.tx_corr, self.num_transmitter_antennas)
        r_rx = exp_corr_mat(self.rx_corr, self.num_receiver_antennas)
        self.spatial_corr = KroneckerModel(r_tx, r_rx)
        self.channel = FlatFadingChannel(
            self.num_transmitter_antennas,
            self.num_receiver_antennas,
            spatial_corr=self.spatial_corr,
            add_awgn=True,
            return_channel=True,
        )

    def call(self, batch_size, ebno_db):
        # Step 1: Generate and encode bits
        input_bits = self.binary_source([batch_size, self.information_bits])
        encoded_bits = self.encoder(input_bits)

        symbols_per_antenna = self.codeword_length_bits // self.num_transmitter_antennas
        encoded_bits = tf.reshape(
            encoded_bits, [batch_size, self.num_transmitter_antennas, symbols_per_antenna]
        )

        # Step 2: Map bits → constellation
        tx_symbols = self.mapper(encoded_bits)

        # Step 3: Reshape for channel [batch*num_symbols, num_tx]
        tx_symbols = tf.transpose(tx_symbols, [0, 2, 1])
        tx_symbols = tf.reshape(tx_symbols, [-1, self.num_transmitter_antennas])

        # Step 4: Pass through channel
        noise_var = ebnodb2no(ebno_db, self.num_bits_per_symbol, self.code_rate)
        noise_var_scalar = tf.reduce_mean(noise_var)
        rx_symbols, channel_response = self.channel(tx_symbols, noise_var_scalar)

        # Step 5: Equalization (LMMSE)
        noise_cov = tf.cast(noise_var_scalar, tf.complex64) * tf.eye(
            self.num_receiver_antennas, dtype=tf.complex64
        )
        noise_cov = tf.expand_dims(noise_cov, 0)
        noise_cov = tf.tile(noise_cov, [tf.shape(rx_symbols)[0], 1, 1])

        eq_symbols, _ = lmmse_equalizer(rx_symbols, channel_response, noise_cov)

        # Step 6: Reshape back [batch, num_tx, num_symbols]
        num_symbols = symbols_per_antenna
        eq_symbols = tf.reshape(eq_symbols, [batch_size, num_symbols, self.num_transmitter_antennas])
        eq_symbols = tf.transpose(eq_symbols, [0, 2, 1])
        eq_symbols = tf.cast(eq_symbols, tf.complex64)

        # Step 7: Demap LLRs → decode bits
        llr = self.demapper(eq_symbols, noise_var_scalar)
        llr = tf.reshape(llr, [batch_size, self.codeword_length_bits])
        recovered_bits = self.decoder(llr)

        return input_bits, recovered_bits
    
def create_baseline_mc(model):
    @tf.function
    def mc_fun(batch_size, ebno_db):
        input_bits, recovered_bits = model(batch_size, ebno_db)
        return input_bits, recovered_bits
    return mc_fun

if __name__ == "__main__":
    configs = ['256qam.yaml']

    for configuration in configs:
        with open(f'{CONFIG_PATH}{configuration}', 'r') as file:
            config = yaml.safe_load(file)

        # ---- Baseline ----
        baseline_model = MIMO_Baseline(config=config)
        mc_baseline = create_baseline_mc(baseline_model)

        ebno_dbs = np.arange(0.0, 14.0, 0.125)
        batch_size = 256
        num_target_block_errors = 500
        max_mc_iter = 100

        ber_base, bler_base = sim_ber(
            mc_baseline,
            ebno_dbs=ebno_dbs,
            batch_size=batch_size,
            num_target_block_errors=num_target_block_errors,
            max_mc_iter=max_mc_iter,
            verbose=True,
        )

        # Save results
        name = configuration.split('.')[0]
        baseline_results = {
            'MODULATION': name,
            'CONFIG': config,
            'BER': ber_base.numpy().tolist(),
            'BLER': bler_base.numpy().tolist(),
        }
        with open(f"{RESULTS_DIR}{name}_baseline_results.yaml", "w") as myfile:
            yaml.dump(baseline_results, myfile)
