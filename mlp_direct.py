"""
MLP-based constellation trained end-to-end (not distilled).
This allows comparison of MLP vs CNN architectures directly.
"""

import os
import tensorflow as tf
import numpy as np
import yaml
from dotenv import load_dotenv
from sionna.phy.utils import sim_ber
from sionna.phy.mapping import Mapper, Demapper, BinarySource, Constellation
from sionna.phy.fec.ldpc.encoding import LDPC5GEncoder
from sionna.phy.fec.ldpc.decoding import LDPC5GDecoder
from sionna.phy.channel import FlatFadingChannel, KroneckerModel
from sionna.phy.channel.utils import exp_corr_mat
from sionna.phy.utils import ebnodb2no
from sionna.phy.mimo import lmmse_equalizer

load_dotenv()
CONFIG_PATH = os.environ.get('CONFIG_DIR')
RESULTS_DIR = os.environ.get('RESULTS_DIR')

tf.get_logger().setLevel('ERROR')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

class MLPConstellationLayer(tf.keras.layers.Layer):
    """MLP-based constellation layer with deep feedforward architecture."""

    def __init__(self, num_bits_per_symbol, initial_points,
                 hidden_units=[512, 256, 128], dropout_rate=0.2, **kwargs):
        super().__init__(**kwargs)
        self.num_bits_per_symbol = num_bits_per_symbol
        self.initial_points = initial_points.numpy() if tf.is_tensor(initial_points) else initial_points
        self.hidden_units = hidden_units
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        # Input projection
        self.input_proj = tf.keras.layers.Dense(
            self.hidden_units[0],
            activation='swish',
            kernel_initializer='he_normal',
            kernel_regularizer=tf.keras.regularizers.l2(1e-4)
        )
        self.input_norm = tf.keras.layers.LayerNormalization()
        self.input_dropout = tf.keras.layers.Dropout(self.dropout_rate)

        # Hidden layers with residual connections
        self.hidden_layers = []
        for i, units in enumerate(self.hidden_units):
            layer_dict = {
                'dense': tf.keras.layers.Dense(
                    units,
                    activation=None,
                    kernel_initializer='he_normal',
                    kernel_regularizer=tf.keras.regularizers.l2(1e-4)
                ),
                'norm': tf.keras.layers.LayerNormalization(),
                'dropout': tf.keras.layers.Dropout(self.dropout_rate)
            }
            if i > 0 and units == self.hidden_units[i-1]:
                # Add residual connection if dimensions match
                layer_dict['residual'] = True
            else:
                layer_dict['residual'] = False
            self.hidden_layers.append(layer_dict)

        # Output projection for real and imaginary parts
        self.out_real = tf.keras.layers.Dense(
            2**self.num_bits_per_symbol,
            kernel_initializer='glorot_uniform'
        )
        self.out_imag = tf.keras.layers.Dense(
            2**self.num_bits_per_symbol,
            kernel_initializer='glorot_uniform'
        )

        # Initialize constellation points
        initial_real = tf.math.real(tf.cast(self.initial_points, tf.complex64))
        initial_imag = tf.math.imag(tf.cast(self.initial_points, tf.complex64))

        self.constellation_real = self.add_weight(
            name='constellation_real',
            shape=(2**self.num_bits_per_symbol,),
            initializer=tf.constant_initializer(initial_real.numpy()),
            trainable=True
        )
        self.constellation_imag = self.add_weight(
            name='constellation_imag',
            shape=(2**self.num_bits_per_symbol,),
            initializer=tf.constant_initializer(initial_imag.numpy()),
            trainable=True
        )

        super().build(input_shape)

    def call(self, inputs, training=False):
        """Forward pass through MLP."""
        # Get current constellation points
        constellation_points = tf.complex(self.constellation_real, self.constellation_imag)

        if inputs is None:
            return constellation_points

        # Input processing
        x = self.input_proj(inputs)
        x = self.input_norm(x, training=training)
        x = self.input_dropout(x, training=training)

        # Hidden layers with optional residual connections
        for layer in self.hidden_layers:
            residual = x if layer['residual'] else None
            x = layer['dense'](x)
            x = layer['norm'](x, training=training)
            x = tf.nn.swish(x)
            if residual is not None:
                x = x + residual
            x = layer['dropout'](x, training=training)

        # Separate real and imaginary processing
        real_part = self.out_real(x)
        imag_part = self.out_imag(x)

        # Combine to complex numbers
        constellation_updates = tf.complex(real_part, imag_part)

        # Power normalization
        avg_power = tf.reduce_mean(tf.square(tf.abs(constellation_updates)), axis=1, keepdims=True)
        constellation_updates = constellation_updates / tf.sqrt(tf.maximum(avg_power, 1e-8))

        # Update trainable constellation points during training
        if training:
            update = tf.reduce_mean(constellation_updates, axis=0)
            update_real = tf.math.real(update)
            update_imag = tf.math.imag(update)

            # Exponential moving average for stability
            self.constellation_real.assign(0.99 * self.constellation_real + 0.01 * update_real)
            self.constellation_imag.assign(0.99 * self.constellation_imag + 0.01 * update_imag)

        return constellation_points

    @property
    def points(self):
        """Return the current constellation points."""
        return tf.complex(self.constellation_real, self.constellation_imag)


class MIMO_MLP(tf.keras.Model):
    """MIMO model with MLP-based constellation."""

    def __init__(self, config=None, training=False):
        super().__init__()
        self.training_mode = training

        self.num_bits_per_symbol = config['num_bits_per_symbol']
        self.num_transmitter_antennas = config['num_transmitter_antennas']
        self.num_receiver_antennas = config['num_receiver_antennas']
        self.num_symbols = config['num_symbols']
        self.tx_corr = config['tx_corr']
        self.rx_corr = config['rx_corr']
        self.codeword_length_bits = self.num_transmitter_antennas * self.num_symbols * self.num_bits_per_symbol
        self.information_bits = self.codeword_length_bits // 2
        self.code_rate = self.information_bits / self.codeword_length_bits
        self.rl_perturbation_variance = 0.01

        # Components
        self.binary_source = BinarySource()

        if not self.training_mode:
            self.encoder = LDPC5GEncoder(n=self.codeword_length_bits, k=self.information_bits)
            self.decoder = LDPC5GDecoder(self.encoder, hard_out=True)

        # Constellation setup with MLP-based processing
        qam_points = Constellation("qam", self.num_bits_per_symbol).points

        # Initialize with QAM points but learn better constellation via MLP
        self.constellation_layer = MLPConstellationLayer(
            num_bits_per_symbol=self.num_bits_per_symbol,
            initial_points=qam_points,
            hidden_units=[512, 256, 128],
            dropout_rate=0.2,
            name='mlp_constellation'
        )

        # Build the layer immediately
        self.constellation_layer.build(input_shape=(None, self.num_bits_per_symbol))

        # Create constellation with trainable points
        self.constellation = Constellation(
            "custom",
            self.num_bits_per_symbol,
            points=self.constellation_layer.points,
            normalize=True,
            center=True,
            trainable=False
        )

        self.mapper = Mapper(constellation=self.constellation)
        self.demapper = Demapper("app", constellation=self.constellation)

        r_tx = exp_corr_mat(self.tx_corr, self.num_transmitter_antennas)
        r_rx = exp_corr_mat(self.rx_corr, self.num_receiver_antennas)
        self.spatial_corr = KroneckerModel(r_tx, r_rx)

        self.channel = FlatFadingChannel(
            self.num_transmitter_antennas,
            self.num_receiver_antennas,
            spatial_corr=self.spatial_corr,
            add_awgn=True,
            return_channel=True
        )

    def call(self, batch_size, ebno_db, perturbation_variance=tf.constant(0.0)):
        # Always use current constellation points
        current_points = self.constellation_layer.points
        self.constellation.points = current_points

        # Step 1: Generate/encode bits
        if self.training_mode:
            encoded_bits = self.binary_source([batch_size, self.codeword_length_bits])
            encoded_bits = tf.reshape(encoded_bits, [batch_size, self.num_transmitter_antennas, -1])
        else:
            input_bits = self.binary_source([batch_size, self.information_bits])
            encoded_bits = self.encoder(input_bits)
            symbols_per_antenna = self.codeword_length_bits // self.num_transmitter_antennas
            encoded_bits = tf.reshape(encoded_bits, [batch_size, self.num_transmitter_antennas, symbols_per_antenna])
            input_bits = tf.reshape(input_bits, [batch_size, self.num_transmitter_antennas, self.information_bits // self.num_transmitter_antennas])

        # Step 3: Mapping
        radio_waves = self.mapper(encoded_bits)

        # Step 4: Add perturbation (for training)
        wave_shape = tf.shape(radio_waves)
        epsilon_r = tf.random.normal(wave_shape, stddev=tf.sqrt(0.5 * perturbation_variance))
        epsilon_i = tf.random.normal(wave_shape, stddev=tf.sqrt(0.5 * perturbation_variance))
        epsilon = tf.complex(epsilon_r, epsilon_i)
        radio_perturbed = radio_waves + epsilon

        # Reshape for channel
        batch_size_tensor = tf.shape(radio_perturbed)[0]
        num_symbols = tf.shape(radio_perturbed)[2]

        radio_perturbed = tf.transpose(radio_perturbed, [0, 2, 1])
        radio_perturbed = tf.reshape(radio_perturbed, [-1, self.num_transmitter_antennas])

        # Step 5: Channel transmission
        noise_level = ebnodb2no(ebno_db, self.num_bits_per_symbol, self.code_rate)
        noise_level_scalar = tf.reduce_mean(noise_level)

        received_signal, channel_response = self.channel(radio_perturbed, noise_level_scalar)

        # Step 6: LMMSE Equalization
        batch_size_channel = tf.shape(received_signal)[0]

        noise_level_complex = tf.cast(noise_level_scalar, tf.complex64)
        noise_covariance_matrix = noise_level_complex * tf.eye(self.num_receiver_antennas, dtype=tf.complex64)
        noise_covariance_matrix = tf.expand_dims(noise_covariance_matrix, axis=0)
        noise_covariance_matrix = tf.tile(noise_covariance_matrix, [batch_size_channel, 1, 1])

        cleaned_signal_flat, _ = lmmse_equalizer(received_signal, channel_response, noise_covariance_matrix)

        # Reshape back
        cleaned_signal = tf.reshape(cleaned_signal_flat, [batch_size_tensor, num_symbols, self.num_transmitter_antennas])
        cleaned_signal = tf.transpose(cleaned_signal, [0, 2, 1])
        cleaned_signal = tf.cast(cleaned_signal, tf.complex64)

        # Step 8: Demapping
        log_likelihood_ratio = self.demapper(cleaned_signal, noise_level_scalar)

        if self.training_mode:
            encoded_bits_flat = tf.reshape(encoded_bits, [batch_size, -1])
            log_likelihood_ratio_flat = tf.reshape(log_likelihood_ratio, [batch_size, -1])

            binary_cross_entropy = tf.reduce_mean(
                tf.nn.sigmoid_cross_entropy_with_logits(
                    labels=tf.cast(encoded_bits_flat, tf.float32),
                    logits=log_likelihood_ratio_flat
                )
            )
            receiver_loss = tf.reduce_mean(binary_cross_entropy)

            # Calculate transmitter loss
            binary_cross_entropy = tf.stop_gradient(binary_cross_entropy)

            radio_waves_transposed = tf.transpose(radio_waves, [0, 2, 1])
            radio_waves_reshaped = tf.reshape(radio_waves_transposed, [-1, self.num_transmitter_antennas])
            perturbation = radio_perturbed - radio_waves_reshaped

            perturbation_power = tf.square(tf.math.real(perturbation)) + tf.square(tf.math.imag(perturbation))
            transmitter_loss = - binary_cross_entropy * perturbation_power / self.rl_perturbation_variance
            transmitter_loss = tf.reduce_mean(transmitter_loss)

            return transmitter_loss, receiver_loss
        else:
            log_likelihood_ratio_flat = tf.reshape(log_likelihood_ratio, [batch_size, self.codeword_length_bits])
            recovered_bits = self.decoder(log_likelihood_ratio_flat)

            recovered_bits_reshaped = tf.reshape(
                recovered_bits,
                [batch_size, self.num_transmitter_antennas, self.information_bits // self.num_transmitter_antennas]
            )

            return input_bits, recovered_bits_reshaped, log_likelihood_ratio_flat


class Training():
    def __init__(self, model, num_iterations=1000, batch_size=128, config=None):
        self.model = model
        self.num_iterations = num_iterations
        self.batch_size = batch_size
        self.ebno_db_min = config['lower_bound']
        self.ebno_db_max = config['upper_bound']

        self.initial_lr = 1e-2
        self.lr_schedule = tf.keras.optimizers.schedules.PolynomialDecay(
            initial_learning_rate=self.initial_lr,
            decay_steps=num_iterations,
            end_learning_rate=1e-4,
            power=0.9
        )
        self.optimizer = tf.keras.optimizers.legacy.Adam(learning_rate=self.lr_schedule)
        self.global_step = tf.Variable(0, dtype=tf.int64, trainable=False)

    def train_step(self, ebno_db, perturbation_variance):
        with tf.GradientTape() as tape:
            transmitter_loss, receiver_loss = self.model(self.batch_size, ebno_db, perturbation_variance, training=True)
            total_loss = receiver_loss + transmitter_loss

        gradients = tape.gradient(total_loss, self.model.trainable_variables)

        grad_sq_sum = tf.constant(0.0, dtype=tf.float32)
        for g in gradients:
            if g is not None:
                grad_sq_sum += tf.reduce_sum(tf.square(g))
        grad_norm = tf.sqrt(tf.maximum(grad_sq_sum, 1e-12))

        clipped_grads = [tf.clip_by_norm(g, 1.0) if g is not None else g for g in gradients]

        self.optimizer.apply_gradients(zip(clipped_grads, self.model.trainable_variables))

        self.global_step.assign_add(1)

        return receiver_loss, transmitter_loss, grad_norm

    def run_training(self):
        for i in range(self.num_iterations):
            progress = i / float(self.num_iterations)
            cur_min = self.ebno_db_min + 2.0 * progress
            cur_max = 6.0 + 4.0 * progress
            ebno_db = tf.random.uniform([self.batch_size], cur_min, cur_max)

            pv = 0.02 * (1.0 - 0.8 * progress) + 0.005
            perturbation_variance = tf.constant(pv, dtype=tf.float32)

            bce, rl_loss, grad_norm = self.train_step(ebno_db, perturbation_variance)

            if i % 20 == 0:
                current_lr = self.lr_schedule(self.global_step)
                print(f'Iteration: {i:5d}/{self.num_iterations} | BCE: {bce.numpy():.4f} | RL: {rl_loss.numpy():.4f} | '
                      f'Grad||: {grad_norm.numpy():.3f} | LR: {current_lr.numpy():.5f} | '
                      f'Eb/No∈[{cur_min:.2f},{cur_max:.2f}] dB | PV: {pv:.4f}')

def create_mc_function(model):
    """Create a Monte Carlo function for sim_ber."""
    @tf.function
    def mc_fun(batch_size, ebno_db):
        input_bits, recovered_bits, llr = model(batch_size, ebno_db, perturbation_variance=tf.constant(0.0))
        return input_bits, recovered_bits, llr
    return mc_fun
