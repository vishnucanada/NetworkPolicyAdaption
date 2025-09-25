import os
import tensorflow as tf
import numpy as np
import time
import matplotlib.pyplot as plt
from dotenv import load_dotenv
import yaml
import sionna
from sionna.phy import Block
from sionna.phy.utils import ebnodb2no, compute_ser, compute_ber, sim_ber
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
        # Handle batch_size properly in both eager and graph modes
        if not tf.executing_eagerly():
            # In graph mode, use tf.shape to get dynamic shape
            batch_size_int = tf.cast(batch_size, tf.int32)
        else:
            # In eager mode, convert to Python int
            batch_size_int = int(batch_size.numpy()) if hasattr(batch_size, 'numpy') else int(batch_size)
        
        # Step 1: Generate and encode bits
        input_bits = self.binary_source([batch_size_int, self.information_bits])
        encoded_bits = self.encoder(input_bits)
        
        # Calculate total bits and symbols per antenna
        total_bits_per_antenna = self.num_symbols * self.num_bits_per_symbol
        
        # Reshape for mapping [batch_size, num_tx, bits_per_antenna]
        encoded_bits_reshaped = tf.reshape(
            encoded_bits,
            [batch_size_int, self.num_transmitter_antennas, total_bits_per_antenna]
        )
        
        # Step 2: Map bits to constellation symbols
        tx_symbols = self.mapper(encoded_bits_reshaped)  # [batch_size, num_tx, num_symbols]
        
        # Step 3: Reshape for channel [batch*num_symbols, num_tx]
        tx_symbols_reshaped = tf.reshape(
            tf.transpose(tx_symbols, [0, 2, 1]),  # [batch_size, num_symbols, num_tx]
            [-1, self.num_transmitter_antennas]   # [batch*num_symbols, num_tx]
        )
        
        # Step 4: Pass through channel
        noise_var = ebnodb2no(ebno_db, self.num_bits_per_symbol, self.code_rate)
        noise_var_scalar = tf.reduce_mean(noise_var)
        rx_symbols, channel_response = self.channel(tx_symbols_reshaped, noise_var_scalar)
        
        # Step 5: Equalization (LMMSE)
        noise_cov = tf.cast(noise_var_scalar, tf.complex64) * tf.eye(
            self.num_receiver_antennas, dtype=tf.complex64
        )
        noise_cov = tf.expand_dims(noise_cov, 0)
        noise_cov = tf.tile(noise_cov, [tf.shape(rx_symbols)[0], 1, 1])
        
        # LMMSE Equalization
        eq_symbols, _ = lmmse_equalizer(rx_symbols, channel_response, noise_cov)
        
        # Step 6: Reshape back [batch, num_tx, num_symbols]
        # First ensure we have the correct number of symbols
        num_symbols = tf.shape(eq_symbols)[0] // batch_size_int
        eq_symbols = tf.reshape(
            eq_symbols,
            [batch_size_int, num_symbols, self.num_transmitter_antennas]  # [batch, num_symbols, num_tx]
        )
        eq_symbols = tf.transpose(eq_symbols, [0, 2, 1])  # [batch, num_tx, num_symbols]
        eq_symbols = tf.cast(eq_symbols, tf.complex64)
        
        # Step 7: Demap LLRs → decode bits
        # Ensure noise_var_scalar is a scalar tensor
        noise_var_scalar = tf.reshape(tf.cast(noise_var_scalar, tf.float32), [])
        
        # Dynamic shape validation that works with symbolic tensors
        shape = tf.shape(eq_symbols)
        tf.debugging.assert_equal(tf.rank(eq_symbols), 3, 
                                message="eq_symbols must be rank 3 [batch, num_tx, num_symbols]")
        tf.debugging.assert_equal(shape[1], self.num_transmitter_antennas,
                                message=f"Expected {self.num_transmitter_antennas} TX antennas, got {{}}".format(shape[1]))
        tf.debugging.assert_equal(shape[2], self.num_symbols,
                                message=f"Expected {self.num_symbols} symbols per TX, got {{}}".format(shape[2]))
        
        # Set static shape information if not already set
        eq_symbols.set_shape([None, self.num_transmitter_antennas, self.num_symbols])
        
        try:
            # Call demapper with proper shape
            llr = self.demapper(eq_symbols, noise_var_scalar)
            
            # Dynamic shape validation for LLR
            llr_shape = tf.shape(llr)
            expected_rank = 3
            tf.debugging.assert_equal(tf.rank(llr), expected_rank,
                                    message=f"LLR must be rank {expected_rank} [batch, num_tx, num_bits]")
            
            # Check dimensions that are known statically
            tf.debugging.assert_equal(llr_shape[1], self.num_transmitter_antennas,
                                    message=f"Expected {self.num_transmitter_antennas} TX antennas in LLR")
            
            # Calculate expected total bits and reshape for decoder
            total_bits = self.num_symbols * self.num_bits_per_symbol
            llr_flat = tf.reshape(llr, [batch_size_int, -1])  # Flatten all but batch dimension
            
            # Ensure we have the right number of bits
            actual_bits = tf.shape(llr_flat)[1]
            expected_bits = self.codeword_length_bits
            
            # Handle potential shape mismatch
            if tf.not_equal(actual_bits, expected_bits):
                llr_flat = tf.reshape(llr_flat, [batch_size_int, expected_bits])
            
            # Ensure final shape matches expected
            llr_flat = tf.reshape(llr_flat, [batch_size_int, expected_bits])
            llr_flat.set_shape([None, self.codeword_length_bits])  # Set static shape
            
            # Decode bits
            recovered_bits = self.decoder(llr_flat)
            
        except Exception as e:
            raise RuntimeError(f"Error in demapping/decoding: {str(e)}")
        
        return input_bits, recovered_bits
    
def create_baseline_mc(model):
    @tf.function
    def mc_fun(batch_size, ebno_db):
        input_bits, recovered_bits = model(batch_size, ebno_db)
        return input_bits, recovered_bits
    return mc_fun

if __name__ == "__main__":
    configs = ['16qam.yaml','64qam.yaml','256qam.yaml']

    for configuration in configs:
        with open(f'{CONFIG_PATH}{configuration}', 'r') as file:
            config = yaml.safe_load(file)

        # ---- Baseline ----
        baseline_model = MIMO_Baseline(config=config)
        mc_baseline = create_baseline_mc(baseline_model)

        lower_bound = config['lower_bound']
        upper_bound = config['upper_bound']
        ebno_dbs = np.arange(lower_bound, upper_bound, 0.25)
        batch_size = 128
        num_target_block_errors = 1000
        max_mc_iter = 1000

        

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
