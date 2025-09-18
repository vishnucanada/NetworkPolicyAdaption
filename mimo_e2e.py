import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
#import logging

from tensorflow.keras import Model
from tensorflow.keras.layers import Layer, Dense

import sionna
from sionna.phy import Block
from sionna.phy.utils import ebnodb2no, compute_ser, compute_ber, PlotBER, sim_ber
from sionna.phy.channel import FlatFadingChannel, KroneckerModel
from sionna.phy.channel.utils import exp_corr_mat
from sionna.phy.mimo import lmmse_equalizer
from sionna.phy.mapping import SymbolDemapper, Mapper, Demapper, BinarySource, QAMSource, Constellation
from sionna.phy.fec.ldpc.encoding import LDPC5GEncoder
from sionna.phy.fec.ldpc.decoding import LDPC5GDecoder
from dotenv import load_dotenv


load_dotenv()

MODEL_DIR = os.environ['MODEL_DIR']

# Set up logging
#logging.basicConfig(level=logging.INFO)
#logger = logging.getLogger(__name__)

sionna.phy.config.seed = 0

class TrainableConstellationLayer(tf.keras.layers.Layer):
    def __init__(self, num_bits_per_symbol, initial_points, **kwargs):
        super().__init__(**kwargs)
        self.num_bits_per_symbol = num_bits_per_symbol
        # Convert to numpy array if it's a tensor
        self.initial_points = initial_points.numpy() if tf.is_tensor(initial_points) else initial_points
    
    def build(self, input_shape):
        # Create trainable weights for constellation points
        # Use numpy arrays for initialization
        initial_points_real = np.real(self.initial_points)
        initial_points_imag = np.imag(self.initial_points)
        
        self.points_r = self.add_weight(
            name="points_real",
            shape=self.initial_points.shape,
            initializer=tf.constant_initializer(initial_points_real),
            trainable=True
        )
        self.points_i = self.add_weight(
            name="points_imag",
            shape=self.initial_points.shape,
            initializer=tf.constant_initializer(initial_points_imag),
            trainable=True
        )
        super().build(input_shape)
    
    def call(self, inputs):
        return tf.complex(self.points_r, self.points_i)
    
    @property
    def points(self):
        if hasattr(self, 'points_r') and hasattr(self, 'points_i'):
            return tf.complex(self.points_r, self.points_i)
        else:
            return tf.constant(self.initial_points, dtype=tf.complex64)
        
class MIMO(Model):
    def __init__(self, training):
        super().__init__()
        self.training = training
        #logger.info(f"Initializing MIMO model in {'training' if training else 'evaluation'} mode")

        self.rl_perturbation_variance = 0.01

        self.codeword_length_bits = 1024
        self.information_bits = 512

        self.code_rate = self.information_bits / self.codeword_length_bits
        self.num_bits_per_symbol = 4  # QAM
        
        self.num_transmitter_antennas = 4
        self.num_receiver_antennas = 16

        self.binary_source = BinarySource()
        if not self.training:
            self.encoder = LDPC5GEncoder(n=self.codeword_length_bits, k=self.information_bits)
            #.info("LDPC encoder initialized")
        
        qam_points = Constellation("qam", self.num_bits_per_symbol).points

        self.constellation_layer = TrainableConstellationLayer(
            self.num_bits_per_symbol, qam_points
        )
        self.constellation = Constellation("custom", self.num_bits_per_symbol,
                                         points=qam_points,
                                         normalize=True, center=True, trainable=True)

        self.mapper = Mapper(constellation=self.constellation)
        #.info("Mapper initialized")

        self.demapper = Demapper("app", constellation=self.constellation)


        r_tx = exp_corr_mat(0.4, 4)
        r_rx = exp_corr_mat(0.7, 16)
        
        self.spatial_corr = KroneckerModel(r_tx, r_rx)
        #logger.info("Spatial correlation model initialized")

        self.channel = FlatFadingChannel(
            self.num_transmitter_antennas,
            self.num_receiver_antennas,
            spatial_corr=self.spatial_corr,
            add_awgn=True,
            return_channel=True
        )
        #logger.info("Channel model initialized")

        if not self.training:
            self.decoder = LDPC5GDecoder(self.encoder, hard_out=True)
            #logger.info("LDPC decoder initialized")

    def call(self, batch_size, ebno_db, perturbation_variance=tf.constant(0.0)):
        #logger.debug(f"Forward pass with batch_size={batch_size}, ebno_db={ebno_db}")
        
        if self.training:
            encoded_bits = self.binary_source([batch_size, self.num_transmitter_antennas, self.codeword_length_bits])
            #logger.debug(f"Generated random bits for training: {encoded_bits.shape}")
        else:
            input_bits = self.binary_source([batch_size, self.num_transmitter_antennas, self.information_bits])
            encoded_bits = self.encoder(input_bits)
            #logger.debug(f"Encoded bits: {encoded_bits.shape}")

        current_points = self.constellation_layer(None)
        self.constellation.points = current_points

        radio_waves = self.mapper(encoded_bits)
        wave_shape = tf.shape(radio_waves)
        #logger.debug(f"Mapped symbols: {radio_waves.shape}")

        # Fix perturbation noise generation
        epsilon_r = tf.random.normal(wave_shape, stddev=tf.sqrt(0.5 * perturbation_variance))
        epsilon_i = tf.random.normal(wave_shape, stddev=tf.sqrt(0.5 * perturbation_variance))
        epsilon = tf.complex(epsilon_r, epsilon_i)
        
        radio_perturbed = radio_waves + epsilon
        radio_perturbed = tf.reshape(radio_perturbed, [-1, self.num_transmitter_antennas])
        #logger.debug(f"Perturbed radio waves: {radio_perturbed.shape}")

        noise_level = ebnodb2no(ebno_db, self.num_bits_per_symbol, self.code_rate)
        #logger.debug(f"Noise level: {noise_level}")

        noise_level_reshaped = tf.reshape(noise_level, [-1, 1, 1])


        #received_signal, channel_response = self.channel(radio_perturbed, noise_level)
        received_signal, channel_response = self.channel(radio_perturbed, noise_level_reshaped)

        received_signal = tf.stop_gradient(received_signal)
        #logger.debug(f"Received signal: {received_signal.shape}, Channel response: {channel_response.shape}")

        channel_response = tf.expand_dims(channel_response, axis=0)  
        channel_response = tf.tile(channel_response, [tf.shape(received_signal)[0], 1, 1, 1])  

        noise_covariance_matrix = tf.complex(noise_level_reshaped * tf.eye(self.num_receiver_antennas, dtype=tf.float32), 0.0)
        #logger.debug(f"Noise covariance matrix: {noise_covariance_matrix.shape}")

        batch_size = tf.shape(received_signal)[0]
        time_steps = tf.shape(received_signal)[1]

        received_signal_flat = tf.reshape(received_signal, [-1, tf.shape(received_signal)[-1]])

        channel_response_flat = tf.reshape(channel_response, [-1, tf.shape(channel_response)[-2], tf.shape(channel_response)[-1]])

        noise_covariance_matrix = tf.expand_dims(noise_covariance_matrix, axis=1) 
        noise_covariance_matrix = tf.tile(noise_covariance_matrix, [1, time_steps, 1, 1]) 
        noise_covariance_flat = tf.reshape(noise_covariance_matrix, [-1, tf.shape(noise_covariance_matrix)[-2], tf.shape(noise_covariance_matrix)[-1]])  # Shape (32*8192, 16, 16)

        cleaned_signal_flat, remaining_uncertainty = lmmse_equalizer(
            received_signal_flat, 
            channel_response_flat, 
            noise_covariance_flat
        )

        #cleaned_signal, remaining_uncertainty = lmmse_equalizer(received_signal, channel_response, noise_covariance_matrix)
        #logger.debug(f"Cleaned signal: {cleaned_signal.shape}")

        # Reshape back to original dimensions
        cleaned_signal = tf.reshape(cleaned_signal_flat, [batch_size, time_steps, -1])
        cleaned_signal = tf.transpose(cleaned_signal, [0, 2, 1])  # Shape: [32, 4, 8192]

        batch_size = tf.shape(cleaned_signal)[0]
        time_steps = tf.shape(cleaned_signal)[2]  # Adjust based on your actual tensor shape
        cleaned_signal = tf.reshape(cleaned_signal, [batch_size, 4, -1, 256])
        #tf.print("Cleaned signal shape:", tf.shape(cleaned_signal))
        #tf.print("Time steps:", time_steps)
        cleaned_signal = tf.reduce_mean(cleaned_signal, axis=2)  # Shape: [32, 4, 256]

        remaining_uncertainty = tf.reshape(remaining_uncertainty, [batch_size, time_steps, -1])  # [32, 8192, 4]
        remaining_uncertainty = tf.transpose(remaining_uncertainty, [0, 2, 1])                   # [32, 4, 8192]
        batch_size = tf.shape(remaining_uncertainty)[0]
        remaining_uncertainty = tf.reshape(remaining_uncertainty, [batch_size, 4, -1, 256])          # [32, 4, 32, 256]
        remaining_uncertainty = tf.reduce_mean(remaining_uncertainty, axis=2) 


        #cleaned_signal = tf.reshape(cleaned_signal, wave_shape)
        channel_response_avg = tf.reduce_mean(channel_response, axis=1)

        # Expand dimensions to match the expected input shape [batch_size, num_symbols, num_rx, num_tx]
        channel_response_avg = tf.expand_dims(channel_response_avg, axis=1)
        channel_response_avg = tf.tile(channel_response_avg, [1, tf.shape(cleaned_signal)[2], 1, 1])

        #log_likelihood_ratio = self.demapper(cleaned_signal, channel_response_avg)
        #channel_response = tf.reshape(channel_response, [batch_size, -1, self.num_transmitter_antennas, self.num_receiver_antennas])
        
        #logger.debug(f"Reshaped cleaned signal: {cleaned_signal.shape}, Reshaped channel response: {channel_response.shape}")

        log_likelihood_ratio = self.demapper(cleaned_signal, remaining_uncertainty)
        #logger.debug(f"LLR shape: {log_likelihood_ratio.shape}")
        
        if self.training:
            # Fix reshape operation
            encoded_bits_reshape = tf.reshape(encoded_bits, [-1, self.codeword_length_bits])
            log_likelihood_ratio_reshape = tf.reshape(log_likelihood_ratio, [-1, self.codeword_length_bits])
            
            binary_cross_entropy = tf.reduce_mean(
                tf.nn.sigmoid_cross_entropy_with_logits(
                    labels=tf.cast(encoded_bits_reshape, tf.float32), 
                    logits=log_likelihood_ratio_reshape
                )
            )
            receiver_loss = tf.reduce_mean(binary_cross_entropy)
            #logger.debug(f"Binary cross entropy: {binary_cross_entropy.numpy()}")

            binary_cross_entropy = tf.stop_gradient(binary_cross_entropy)
            radio_perturbed = tf.stop_gradient(radio_perturbed)
            radio_waves_reshaped = tf.reshape(radio_waves, [-1, self.num_transmitter_antennas])
            perturbation = radio_perturbed - radio_waves_reshaped

            transmitter_loss = tf.square(tf.math.real(perturbation)) + tf.square(tf.math.imag(perturbation))
            transmitter_loss = - binary_cross_entropy * transmitter_loss / self.rl_perturbation_variance
            transmitter_loss = tf.reduce_mean(transmitter_loss)
            #logger.debug(f"Transmitter loss: {transmitter_loss.numpy()}")

            return transmitter_loss, receiver_loss
        else:
            log_likelihood_ratio_reshaped = tf.reshape(log_likelihood_ratio, [-1, self.codeword_length_bits])
            recovered_bits = self.decoder(log_likelihood_ratio_reshaped)
            #logger.debug(f"Recovered bits: {recovered_bits.shape}")

            #recovered_bits_reshaped = tf.reshape(recovered_bits, tf.shape(encoded_bits))
            recovered_bits_reshaped = tf.reshape(
                recovered_bits, 
                [batch_size, self.num_transmitter_antennas, self.information_bits]
            )

            tf.debugging.assert_equal(tf.shape(encoded_bits), tf.shape(recovered_bits_reshaped),
                        message="Encoded and decoded bits shape mismatch")
            return input_bits, recovered_bits_reshaped


class Training():
    def __init__(self, model, num_iterations=1000, iterations_fine_tune=100, batch_size=128):
        self.model = model
        self.num_iterations = num_iterations
        self.iterations_fine_tune = iterations_fine_tune
        self.batch_size = batch_size
        self.ebno_db_min = 4.0
        self.ebno_db_max = 8.0
        #logger.info(f"Training initialized with batch_size={batch_size}, iterations={num_iterations}")

    def run_training(self):
        #logger.info("Starting training process")
        optimizer_transmitter = tf.keras.optimizers.legacy.Adam()
        optimizer_receiver = tf.keras.optimizers.legacy.Adam()

        def train_transmitter():
            ebno_db = tf.random.uniform([self.batch_size], self.ebno_db_min, self.ebno_db_max)
            with tf.GradientTape() as tape:
                transmitter_loss, _ = self.model(self.batch_size, ebno_db, perturbation_variance=0.01)
            gradients = tape.gradient(transmitter_loss, self.model.trainable_variables)
            optimizer_transmitter.apply_gradients(zip(gradients, self.model.trainable_variables))
            #logger.debug(f"Transmitter training step completed, loss: {transmitter_loss.numpy()}")
        
        def train_receiver():
            ebno_db = tf.random.uniform([self.batch_size], self.ebno_db_min, self.ebno_db_max)
            with tf.GradientTape() as tape:
                _, receiver_loss = self.model(self.batch_size, ebno_db)
            gradients = tape.gradient(receiver_loss, self.model.trainable_variables)
            optimizer_receiver.apply_gradients(zip(gradients, self.model.trainable_variables))
            #logger.debug(f"Receiver training step completed, loss: {receiver_loss.numpy()}")
            return receiver_loss

        for i in range(self.num_iterations):
            #logger.info(f"Iteration {i}/{self.num_iterations}")
            for _ in range(10):
                receiver_loss = train_receiver()
            train_transmitter()
            if i % 10 == 0:
                #logger.info(f'Iteration: {i}/{self.num_iterations}, BCE: {receiver_loss.numpy():.4f}')
                print(f'Iteration: {i}/{self.num_iterations}, BCE: {receiver_loss.numpy():.4f}')
        
        #logger.info("Receiver fine-tuning")
        for i in range(self.iterations_fine_tune):
            receiver_loss = train_receiver()
            if i % 10 == 0:
                #logger.info(f'Fine Tune: {i}/{self.iterations_fine_tune}, BCE: {receiver_loss.numpy():.4f}')
                print(f'Fine Tune: {i}/{self.iterations_fine_tune}, BCE: {receiver_loss.numpy():.4f}')

# Example usage
if __name__ == "__main__":
    # Create model
    model = MIMO(training=True)
    
    # Create trainer
    trainer = Training(model, num_iterations=1, iterations_fine_tune=10, batch_size=1)
    
    # Run training
    trainer.run_training()

    model.save_weights(MODEL_DIR)
    print(model.summary())

    #plot_ber = PlotBER()
    model_test = MIMO(training=False)
    model_test.load_weights(MODEL_DIR)


    #plot_ber.simulate(model,
    #        np.arange(4.0, 8.0, 0.5),
    #        batch_size=128,
    #        max_mc_iter=1000,
    #        num_target_block_errors=200,
    #        legend="Kronecker model")
    _, bler_conv = sim_ber(model_test, np.arange(4.0, 8.0, 0.5), batch_size=1,
                          num_target_block_errors=1000, max_mc_iter=100, graph_mode="xla")