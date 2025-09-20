import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import sionna
from sionna.phy import Block
from sionna.phy.utils import ebnodb2no, compute_ser, compute_ber, PlotBER, sim_ber
from sionna.phy.channel import FlatFadingChannel, KroneckerModel
from sionna.phy.channel.utils import exp_corr_mat
from sionna.phy.mimo import lmmse_equalizer
from sionna.phy.mapping import SymbolDemapper, Mapper, BinarySource, QAMSource, Constellation
from sionna.phy.fec.ldpc.encoding import LDPC5GEncoder
from sionna.phy.fec.ldpc.decoding import LDPC5GDecoder
from dotenv import load_dotenv

load_dotenv()
MODEL_DIR = os.environ['MODEL_DIR']
sionna.phy.config.seed = 0

class TrainableConstellationLayer(tf.keras.layers.Layer):
    def __init__(self, num_bits_per_symbol, initial_points, **kwargs):
        super().__init__(**kwargs)
        self.num_bits_per_symbol = num_bits_per_symbol
        self.initial_points = initial_points.numpy() if tf.is_tensor(initial_points) else initial_points
    
    def build(self, input_shape):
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
            initializer=tf.constant_initializer(initial_points_points_imag),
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
        
        qam_points = Constellation("qam", self.num_bits_per_symbol).points
        self.constellation_layer = TrainableConstellationLayer(
            self.num_bits_per_symbol, qam_points
        )
        self.constellation = Constellation("custom", self.num_bits_per_symbol,
                                         points=qam_points,
                                         normalize=True, center=True, trainable=True)

        self.mapper = Mapper(constellation=self.constellation)
        self.demapper = SymbolDemapper("app", constellation=self.constellation)

        r_tx = exp_corr_mat(0.4, 4)
        r_rx = exp_corr_mat(0.7, 16)
        self.spatial_corr = KroneckerModel(r_tx, r_rx)
        
        self.channel = FlatFadingChannel(
            self.num_transmitter_antennas,
            self.num_receiver_antennas,
            spatial_corr=self.spatial_corr,
            add_awgn=True,
            return_channel=True
        )
        
        if not self.training:
            self.decoder = LDPC5GDecoder(self.encoder, hard_out=True)

    def call(self, batch_size, ebno_db, perturbation_variance=tf.constant(0.0)):
        # Generate bits
        if self.training:
            # Generate random bits for training
            encoded_bits = self.binary_source([batch_size, self.codeword_length_bits])
            encoded_bits = tf.reshape(encoded_bits, [batch_size, self.num_transmitter_antennas, -1])
            tf.print("Training mode - Encoded bits shape:", tf.shape(encoded_bits))
        else:
            # Generate and encode bits for evaluation
            input_bits = self.binary_source([batch_size, self.information_bits])
            encoded_bits = self.encoder(input_bits)
            encoded_bits = tf.reshape(encoded_bits, [batch_size, self.num_transmitter_antennas, -1])
            tf.print("Eval mode - Input bits shape:", tf.shape(input_bits))
            tf.print("Eval mode - Encoded bits shape:", tf.shape(encoded_bits))

        # Update constellation
        current_points = self.constellation_layer(None)
        self.constellation.points = current_points
        tf.print("Constellation points:", current_points)

        # Map to symbols
        radio_waves = self.mapper(encoded_bits)
        tf.print("Mapped symbols shape:", tf.shape(radio_waves))
        
        # Add perturbation
        wave_shape = tf.shape(radio_waves)
        epsilon_r = tf.random.normal(wave_shape, stddev=tf.sqrt(0.5 * perturbation_variance))
        epsilon_i = tf.random.normal(wave_shape, stddev=tf.sqrt(0.5 * perturbation_variance))
        epsilon = tf.complex(epsilon_r, epsilon_i)
        radio_perturbed = radio_waves + epsilon
        radio_perturbed = tf.reshape(radio_perturbed, [-1, self.num_transmitter_antennas])
        tf.print("Perturbed symbols shape:", tf.shape(radio_perturbed))

        # Channel transmission
        noise_level = ebnodb2no(ebno_db, self.num_bits_per_symbol, self.code_rate)
        noise_level_reshaped = tf.reshape(noise_level, [-1, 1, 1])
        tf.print("Noise level:", noise_level)
        
        received_signal, channel_response = self.channel(radio_perturbed, noise_level_reshaped)
        received_signal = tf.stop_gradient(received_signal)
        tf.print("Received signal shape:", tf.shape(received_signal))
        tf.print("Channel response shape:", tf.shape(channel_response))

        # Prepare for equalization
        batch_size = tf.shape(received_signal)[0]
        time_steps = tf.shape(received_signal)[1]
        received_signal_flat = tf.reshape(received_signal, [-1, tf.shape(received_signal)[-1]])
        
        channel_response = tf.expand_dims(channel_response, axis=0)
        channel_response = tf.tile(channel_response, [tf.shape(received_signal)[0], 1, 1, 1])
        channel_response_flat = tf.reshape(channel_response, [-1, tf.shape(channel_response)[-2], tf.shape(channel_response)[-1]])
        
        noise_covariance_matrix = tf.complex(noise_level_reshaped * tf.eye(self.num_receiver_antennas, dtype=tf.float32), 0.0)
        noise_covariance_matrix = tf.expand_dims(noise_covariance_matrix, axis=1)
        noise_covariance_matrix = tf.tile(noise_covariance_matrix, [1, time_steps, 1, 1])
        noise_covariance_flat = tf.reshape(noise_covariance_matrix, [-1, tf.shape(noise_covariance_matrix)[-2], tf.shape(noise_covariance_matrix)[-1]])
        tf.print("Noise covariance shape:", tf.shape(noise_covariance_flat))

        # LMMSE Equalization
        cleaned_signal_flat, remaining_uncertainty_flat = lmmse_equalizer(
            received_signal_flat, 
            channel_response_flat, 
            noise_covariance_flat
        )
        tf.print("Equalized signal shape:", tf.shape(cleaned_signal_flat))
        tf.print("Remaining uncertainty shape:", tf.shape(remaining_uncertainty_flat))

        # Reshape equalized signal
        cleaned_signal = tf.reshape(cleaned_signal_flat, [batch_size, time_steps, -1])
        cleaned_signal = tf.transpose(cleaned_signal, [0, 2, 1])
        remaining_uncertainty = tf.reshape(remaining_uncertainty_flat, [batch_size, time_steps, -1])
        remaining_uncertainty = tf.transpose(remaining_uncertainty, [0, 2, 1])
        tf.print("Reshaped cleaned signal:", tf.shape(cleaned_signal))
        tf.print("Reshaped uncertainty:", tf.shape(remaining_uncertainty))

        # Prepare for demapping
        x_hat_flat = tf.reshape(cleaned_signal, [batch_size, -1])
        no_flat = tf.reshape(remaining_uncertainty, [batch_size, -1])
        tf.print("x_hat_flat shape:", tf.shape(x_hat_flat))
        tf.print("no_flat shape:", tf.shape(no_flat))

        # Demap to LLRs
        log_likelihood_ratio = self.demapper(x_hat_flat, no_flat)
        tf.print("LLR shape:", tf.shape(log_likelihood_ratio))
        
        if self.training:
            # Training loss calculation
            encoded_bits_flat = tf.reshape(encoded_bits, [batch_size, -1])
            tf.print("Encoded bits flat shape:", tf.shape(encoded_bits_flat))
            
            binary_cross_entropy = tf.reduce_mean(
                tf.nn.sigmoid_cross_entropy_with_logits(
                    labels=tf.cast(encoded_bits_flat, tf.float32), 
                    logits=log_likelihood_ratio
                )
            )
            receiver_loss = tf.reduce_mean(binary_cross_entropy)
            tf.print("Receiver loss:", receiver_loss)

            binary_cross_entropy = tf.stop_gradient(binary_cross_entropy)
            radio_perturbed = tf.stop_gradient(radio_perturbed)
            radio_waves_reshaped = tf.reshape(radio_waves, [-1, self.num_transmitter_antennas])
            perturbation = radio_perturbed - radio_waves_reshaped

            transmitter_loss = tf.square(tf.math.real(perturbation)) + tf.square(tf.math.imag(perturbation))
            transmitter_loss = - binary_cross_entropy * transmitter_loss / self.rl_perturbation_variance
            transmitter_loss = tf.reduce_mean(transmitter_loss)
            tf.print("Transmitter loss:", transmitter_loss)

            return transmitter_loss, receiver_loss
        else:
            # Decoding
            log_likelihood_ratio_reshaped = tf.reshape(log_likelihood_ratio, [-1, self.codeword_length_bits])
            recovered_bits = self.decoder(log_likelihood_ratio_reshaped)
            tf.print("Recovered bits shape:", tf.shape(recovered_bits))
            
            # Reshape to match input bits
            recovered_bits_reshaped = tf.reshape(
                recovered_bits, 
                [batch_size, self.num_transmitter_antennas, self.information_bits]
            )
            tf.print("Recovered bits reshaped:", tf.shape(recovered_bits_reshaped))
            
            # Check shapes match
            tf.debugging.assert_equal(tf.shape(input_bits), tf.shape(recovered_bits_reshaped),
                        message="Input and recovered bits shape mismatch")
            
            return input_bits, recovered_bits_reshaped

class Training():
    def __init__(self, model, num_iterations=1000, iterations_fine_tune=100, batch_size=128):
        self.model = model
        self.num_iterations = num_iterations
        self.iterations_fine_tune = iterations_fine_tune
        self.batch_size = batch_size
        self.ebno_db_min = 4.0
        self.ebno_db_max = 8.0

    def run_training(self):
        optimizer_transmitter = tf.keras.optimizers.legacy.Adam()
        optimizer_receiver = tf.keras.optimizers.legacy.Adam()

        def train_transmitter():
            ebno_db = tf.random.uniform([self.batch_size], self.ebno_db_min, self.ebno_db_max)
            with tf.GradientTape() as tape:
                transmitter_loss, _ = self.model(self.batch_size, ebno_db, perturbation_variance=0.01)
            gradients = tape.gradient(transmitter_loss, self.model.trainable_variables)
            optimizer_transmitter.apply_gradients(zip(gradients, self.model.trainable_variables))
        
        def train_receiver():
            ebno_db = tf.random.uniform([self.batch_size], self.ebno_db_min, self.ebno_db_max)
            with tf.GradientTape() as tape:
                _, receiver_loss = self.model(self.batch_size, ebno_db)
            gradients = tape.gradient(receiver_loss, self.model.trainable_variables)
            optimizer_receiver.apply_gradients(zip(gradients, self.model.trainable_variables))
            return receiver_loss

        for i in range(self.num_iterations):
            for _ in range(10):
                receiver_loss = train_receiver()
            train_transmitter()
            if i % 10 == 0:
                print(f'Iteration: {i}/{self.num_iterations}, BCE: {receiver_loss.numpy():.4f}')
        
        for i in range(self.iterations_fine_tune):
            receiver_loss = train_receiver()
            if i % 10 == 0:
                print(f'Fine Tune: {i}/{self.iterations_fine_tune}, BCE: {receiver_loss.numpy():.4f}')

if __name__ == "__main__":
    # Create and train model
    model = MIMO(training=True)
    trainer = Training(model, num_iterations=10, iterations_fine_tune=10, batch_size=32)
    trainer.run_training()
    model.save_weights(MODEL_DIR)
    print(model.summary())

    # Test model
    model_test = MIMO(training=False)
    model_test.load_weights(MODEL_DIR)
    
    # Run simulation with debugging
    print("\nRunning BER simulation with debugging...")
    ebno_dbs = np.array([4.0, 6.0, 8.0])
    ber, bler = sim_ber(
        model_test,
        ebno_dbs,
        batch_size=32,
        num_target_block_errors=100,
        max_mc_iter=1000,
        graph_mode="xla"
    )
    
    print("\nSimulation Results:")
    for i, ebno in enumerate(ebno_dbs):
        print(f"EBNO: {ebno} dB, BER: {ber[i]:.4f}, BLER: {bler[i]:.4f}")