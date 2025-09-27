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
#NPA_MODEL = os.environ.get('NPA_MODEL', '/tmp/model')
CONFIG_PATH = os.environ.get('CONFIG_DIR')
RESULTS_DIR = os.environ.get('RESULTS_DIR')
    
tf.random.set_seed(42)
np.random.seed(42)

class CNNConstellationLayer(tf.keras.layers.Layer):
    """Enhanced CNN-based constellation layer with batch normalization, dropout, and advanced techniques."""
    
    def __init__(self, num_bits_per_symbol, initial_points, filters=64, kernel_size=3, 
                 dropout_rate=0.3, l2_reg=1e-4, use_residual=True, use_attention=False, **kwargs):
        super().__init__(**kwargs)
        self.num_bits_per_symbol = num_bits_per_symbol
        self.initial_points = initial_points.numpy() if tf.is_tensor(initial_points) else initial_points
        self.filters = filters
        self.kernel_size = kernel_size
        self.dropout_rate = dropout_rate
        self.l2_reg = l2_reg
        self.use_residual = use_residual
        self.use_attention = use_attention
        
    def build(self, input_shape):
        self.grid_size = int(2 ** (self.num_bits_per_symbol // 2))
        kernel_regularizer = tf.keras.regularizers.l2(self.l2_reg)
        
        # Enhanced initial projection with batch norm and dropout
        self.dense1 = tf.keras.layers.Dense(
            units=self.grid_size * self.grid_size * 2,  # Increased capacity
            kernel_initializer='he_normal',
            kernel_regularizer=kernel_regularizer,
            use_bias=False  # Batch norm will add bias
        )
        self.bn1 = tf.keras.layers.BatchNormalization()
        self.dropout1 = tf.keras.layers.Dropout(self.dropout_rate)
        
        # Reshape for CNN processing
        self.reshape = tf.keras.layers.Reshape((self.grid_size, self.grid_size, 1))
        
        # First CNN block with batch norm and dropout
        self.conv1 = tf.keras.layers.Conv2D(
            filters=self.filters,
            kernel_size=self.kernel_size,
            padding='same',
            kernel_initializer='he_normal',
            kernel_regularizer=kernel_regularizer,
            use_bias=False
        )
        self.bn2 = tf.keras.layers.BatchNormalization()
        self.dropout2 = tf.keras.layers.Dropout(self.dropout_rate)
        
        # Second CNN block
        self.conv2 = tf.keras.layers.Conv2D(
            filters=self.filters,
            kernel_size=self.kernel_size,
            padding='same',
            kernel_initializer='he_normal',
            kernel_regularizer=kernel_regularizer,
            use_bias=False
        )
        self.bn3 = tf.keras.layers.BatchNormalization()
        
        # Residual connection if enabled
        self.res_conv = tf.keras.layers.Conv2D(
            filters=self.filters,
            kernel_size=1,
            padding='same',
            kernel_initializer='he_normal'
        )
        
        
        
        self.dropout3 = tf.keras.layers.Dropout(self.dropout_rate)
        
        # Global Average Pooling instead of Flatten (better for regularization)
        self.gap = tf.keras.layers.GlobalAveragePooling2D()
        
        # Enhanced final projection with separate real/imaginary paths
        self.dense_real = tf.keras.layers.Dense(
            units=2**self.num_bits_per_symbol,
            kernel_initializer='glorot_uniform',
            kernel_regularizer=kernel_regularizer
        )
        self.dense_imag = tf.keras.layers.Dense(
            units=2**self.num_bits_per_symbol,
            kernel_initializer='glorot_uniform',
            kernel_regularizer=kernel_regularizer
        )
        
        # Enhanced learnable parameters with constraints
        self.scale = self.add_weight(
            name='scale',
            shape=(1,),
            initializer=tf.constant_initializer(1.0),
            trainable=True,
            constraint=tf.keras.constraints.NonNeg()  # Scale should be positive
        )
        self.bias = self.add_weight(
            name='bias',
            shape=(1,),
            initializer='zeros',
            trainable=True
        )
        
        # Power normalization constraint
        self.power_constraint = self.add_weight(
            name='power_constraint',
            shape=(1,),
            initializer=tf.constant_initializer(1.0),
            trainable=False
        )
        
        self.initial_points_tensor = tf.constant(
            self.initial_points, 
            dtype=tf.complex64,
            name='initial_points'
        )
        
        super().build(input_shape)
    
    def residual_block(self, x, training=False):
        """Residual block with skip connection."""
        if self.use_residual:
            residual = self.res_conv(x)
            
        # First conv + BN + activation
        x = self.conv1(x)
        x = self.bn2(x, training=training)
        x = tf.nn.leaky_relu(x, alpha=0.1)  # Better than ReLU
        x = self.dropout2(x, training=training)
        
        # Second conv + BN
        x = self.conv2(x)
        x = self.bn3(x, training=training)
        
        # Add residual connection if enabled
        x = x + residual
        
        x = tf.nn.leaky_relu(x, alpha=0.1)
        return x
    
    def call(self, inputs, training=False):
        """Enhanced forward pass with batch normalization and dropout."""
        batch_size = tf.shape(inputs)[0]
        
        # Enhanced initial processing
        x = self.dense1(inputs)
        x = self.bn1(x, training=training)
        x = tf.nn.leaky_relu(x, alpha=0.1)  # Leaky ReLU for better gradients
        x = self.dropout1(x, training=training)
        
        # Reshape for CNN
        x = self.reshape(x)
        
        # Process through enhanced CNN with residuals
        x = self.residual_block(x, training=training)
        x = self.dropout3(x, training=training)
        
        
       
        x = self.gap(x)
        
        # Separate real and imaginary processing (CRITICAL FIX - keep batch dimension)
        real_part = self.dense_real(x)  # [batch_size, 2**num_bits]
        imag_part = self.dense_imag(x)  # [batch_size, 2**num_bits]
        
        # Apply scale and bias
        real_part = real_part * self.scale + self.bias
        imag_part = imag_part * self.scale + self.bias
        
        # Combine to complex numbers (KEEP BATCH DIMENSION)
        constellation = tf.complex(real_part, imag_part)  # [batch_size, 2**num_bits]
        
        # Power normalization (applied per batch element)
        avg_power = tf.reduce_mean(tf.square(tf.abs(constellation)), axis=1, keepdims=True)
        constellation = constellation / tf.sqrt(avg_power) * self.power_constraint
        
        # For compatibility with existing code, return average over batch
        # But this should be changed to return the full batch in your training
        constellation_avg = tf.reduce_mean(constellation, axis=0)
        
        return constellation_avg
    
    @property
    def points(self):
        """Return the current constellation points."""
        if not hasattr(self, 'dense1'):
            return tf.constant(self.initial_points, dtype=tf.complex64)
            
        try:
            dummy_input = tf.ones([1, self.num_bits_per_symbol], dtype=tf.float32)
            return self.call(dummy_input, training=False)
        except Exception as e:
            print(f"Warning: Could not generate constellation points: {e}")
            return tf.constant(self.initial_points, dtype=tf.complex64)

    
    def call(self, inputs):
        """Forward pass of the CNN constellation layer.
        
        Args:
            inputs: Tensor of shape [batch_size, num_bits_per_symbol] containing input bits
            
        Returns:
            Complex64 tensor of shape [2**num_bits_per_symbol] containing constellation points
        """
        # If no input (during initialization), return the initial QAM points
        if inputs is None:
            return tf.constant(self.initial_points, dtype=tf.complex64)
            
        # Process through the network
        batch_size = tf.shape(inputs)[0]
        
        # Initial dense layer
        x = self.dense1(inputs)
        
        # Reshape for CNN
        x = self.reshape(x)
        
        # Process through CNN
        x = self.conv1(x)
        x = self.conv2(x)
        
        # Final projection
        x = self.flatten(x)
        x = self.dense2(x)
        
        # Reshape to [batch_size, 2, 2**num_bits_per_symbol]
        x = tf.reshape(x, [batch_size, 2, -1])
        
        # Separate real and imaginary parts
        real_part = x[:, 0, :]
        imag_part = x[:, 1, :]
        
        # Average over the batch first
        real_avg = tf.reduce_mean(real_part, axis=0)
        imag_avg = tf.reduce_mean(imag_part, axis=0)
        
        # Combine to complex numbers after averaging
        constellation = tf.complex(real_avg, imag_avg)
        
        # Apply learned scale and bias to the averaged constellation
        scale_cplx = tf.cast(self.scale, tf.complex64)
        bias_cplx = tf.cast(self.bias, tf.complex64)
        return scale_cplx * constellation + bias_cplx
    
    @property
    def points(self):
        """Return the current constellation points."""
        # Return the initial points if the model hasn't been built yet
        if not hasattr(self, 'dense1'):
            return tf.constant(self.initial_points, dtype=tf.complex64)
            
        # For evaluation, use a dummy input to get the current constellation
        try:
            dummy_input = tf.ones([1, self.num_bits_per_symbol], dtype=tf.float32)
            return self.call(dummy_input)
        except Exception as e:
            print(f"Warning: Could not generate constellation points: {e}")
            return tf.constant(self.initial_points, dtype=tf.complex64)

class MIMO_Fixed(tf.keras.Model):
    """Fixed version of the MIMO model using LMMSE equalizer."""
    
    def __init__(self, config=None, training=False):
        super().__init__()
        self.training = training
        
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
        
        if not self.training:
            self.encoder = LDPC5GEncoder(n=self.codeword_length_bits, k=self.information_bits)
            self.decoder = LDPC5GDecoder(self.encoder, hard_out=True)
        
        # Constellation setup with CNN-based processing
        qam_points = Constellation("qam", self.num_bits_per_symbol).points
        
        # Initialize with QAM points but learn a better constellation
        self.constellation_layer = CNNConstellationLayer(
            num_bits_per_symbol=self.num_bits_per_symbol,
            initial_points=qam_points,
            filters=64,  # Number of filters in the CNN
            kernel_size=3,  # Kernel size for the CNN
            name='cnn_constellation'
        )
        
        # Create the constellation with initial points
        # We'll update the points after the first forward pass
        self.constellation = Constellation(
            "custom", 
            self.num_bits_per_symbol,
            points=qam_points,  # Start with standard QAM points
            normalize=True, 
            center=True, 
            trainable=False  # Points are learned by the CNN, not directly
        )
        
        # Flag to track if we've done the first forward pass
        self._first_forward_done = False
        
        self.mapper = Mapper(constellation=self.constellation)
        self.demapper = Demapper("app", constellation=self.constellation)

        
        r_tx = exp_corr_mat(self.tx_corr, self.num_transmitter_antennas)  # Increased from 0.7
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
        # Step 1: Generate/encode bits
        if self.training:
            encoded_bits = self.binary_source([batch_size, self.codeword_length_bits])
            encoded_bits = tf.reshape(encoded_bits, [batch_size, self.num_transmitter_antennas, -1])
            
            # For training, we'll use the current constellation points
            if not self._first_forward_done:
                # On first forward pass, update the constellation points
                current_points = self.constellation_layer.points
                self.constellation.points = current_points
                self._first_forward_done = True
        else:
            # Generate information bits for the entire batch
            input_bits = self.binary_source([batch_size, self.information_bits])
            # Encode them
            encoded_bits = self.encoder(input_bits)  # [batch_size, codeword_length_bits]
            # Reshape to distribute across antennas
            symbols_per_antenna = self.codeword_length_bits // self.num_transmitter_antennas
            encoded_bits = tf.reshape(encoded_bits, [batch_size, self.num_transmitter_antennas, symbols_per_antenna])
            # Also reshape input_bits for return
            input_bits = tf.reshape(input_bits, [batch_size, self.num_transmitter_antennas, self.information_bits // self.num_transmitter_antennas])
            
            # For evaluation, always use the current constellation points
            current_points = self.constellation_layer.points
            self.constellation.points = current_points

        # Step 3: Mapping
        radio_waves = self.mapper(encoded_bits)

        # Step 4: Add perturbation (for training)
        wave_shape = tf.shape(radio_waves)
        epsilon_r = tf.random.normal(wave_shape, stddev=tf.sqrt(0.5 * perturbation_variance))
        epsilon_i = tf.random.normal(wave_shape, stddev=tf.sqrt(0.5 * perturbation_variance))
        epsilon = tf.complex(epsilon_r, epsilon_i)
        radio_perturbed = radio_waves + epsilon
        
        # CRITICAL FIX: Proper reshaping for channel
        # The channel expects [batch*symbols, num_tx] format
        batch_size_tensor = tf.shape(radio_perturbed)[0]
        num_symbols = tf.shape(radio_perturbed)[2]
        
        # Reshape from [batch, num_tx, num_symbols] to [batch*num_symbols, num_tx]
        radio_perturbed = tf.transpose(radio_perturbed, [0, 2, 1])  # [batch, num_symbols, num_tx]
        radio_perturbed = tf.reshape(radio_perturbed, [-1, self.num_transmitter_antennas])  # [batch*num_symbols, num_tx]

        # Step 5: Channel transmission
        noise_level = ebnodb2no(ebno_db, self.num_bits_per_symbol, self.code_rate)
        # Use a single noise level value for the entire batch
        noise_level_scalar = tf.reduce_mean(noise_level)
        
        received_signal, channel_response = self.channel(radio_perturbed, noise_level_scalar)
        received_signal = tf.stop_gradient(received_signal)

        # Step 6: LMMSE Equalization with proper noise covariance
        # Create proper noise covariance matrix - FIX THE DTYPE ISSUE
        batch_size_channel = tf.shape(received_signal)[0]
        
        # CRITICAL FIX: Cast noise_level to complex64 BEFORE creating the matrix
        noise_level_complex = tf.cast(noise_level_scalar, tf.complex64)
        noise_covariance_matrix = noise_level_complex * tf.eye(self.num_receiver_antennas, dtype=tf.complex64)
        noise_covariance_matrix = tf.expand_dims(noise_covariance_matrix, axis=0)
        noise_covariance_matrix = tf.tile(noise_covariance_matrix, [batch_size_channel, 1, 1])
        
        # Apply LMMSE equalization
        # LMMSE equalizer returns (x_hat, no_eff) where x_hat is the equalized signal
        cleaned_signal_flat, _ = lmmse_equalizer(received_signal, channel_response, noise_covariance_matrix)
        
        # Step 7: Reshape back to original format
        # [batch*num_symbols, num_tx] -> [batch, num_tx, num_symbols]
        # Note: cleaned_signal_flat is real-valued output from LMMSE equalizer
        cleaned_signal = tf.reshape(cleaned_signal_flat, [batch_size_tensor, num_symbols, self.num_transmitter_antennas])
        cleaned_signal = tf.transpose(cleaned_signal, [0, 2, 1])  # [batch, num_tx, num_symbols]
        
        # Convert to complex for demapper (LMMSE output is real)
        cleaned_signal = tf.cast(cleaned_signal, tf.complex64)

        # Step 8: Demapping
        log_likelihood_ratio = self.demapper(cleaned_signal, noise_level_scalar)

        if self.training:
            # Training mode - return losses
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
            radio_perturbed = tf.stop_gradient(radio_perturbed)
            # Reshape radio_waves to match radio_perturbed format
            radio_waves_transposed = tf.transpose(radio_waves, [0, 2, 1])  # [batch, num_symbols, num_tx]
            radio_waves_reshaped = tf.reshape(radio_waves_transposed, [-1, self.num_transmitter_antennas])  # [batch*num_symbols, num_tx]
            perturbation = radio_perturbed - radio_waves_reshaped

            transmitter_loss = tf.square(tf.math.real(perturbation)) + tf.square(tf.math.imag(perturbation))
            transmitter_loss = - binary_cross_entropy * transmitter_loss / self.rl_perturbation_variance
            transmitter_loss = tf.reduce_mean(transmitter_loss)

            return transmitter_loss, receiver_loss
        else:
            # Evaluation mode - decode and return bits
            # Reshape LLR to match codeword structure: [batch_size, codeword_length_bits]
            log_likelihood_ratio_flat = tf.reshape(log_likelihood_ratio, [batch_size, self.codeword_length_bits])
            recovered_bits = self.decoder(log_likelihood_ratio_flat)  # [batch_size, information_bits]
            
            # Reshape to match input_bits structure
            recovered_bits_reshaped = tf.reshape(
                recovered_bits, 
                [batch_size, self.num_transmitter_antennas, self.information_bits // self.num_transmitter_antennas]
            )

            return input_bits, recovered_bits_reshaped

class Training():
    def __init__(self, model, num_iterations=1000, batch_size=128, config=None):
        self.model = model
        self.num_iterations = num_iterations
        self.batch_size = batch_size
        self.ebno_db_min = config['lower_bound']   # Starting lower bound; curriculum increases this over time
        self.ebno_db_max = config['upper_bound']   # Ending upper bound; curriculum ramps towards this
        # Learning-rate schedule for 64-QAM stability
        self.initial_lr = 1e-1  
        self.lr_schedule = tf.keras.optimizers.schedules.PolynomialDecay(
            initial_learning_rate=self.initial_lr,
            decay_steps=num_iterations,
            end_learning_rate=1e-3,
            power=0.9
        )
        self.optimizer = tf.keras.optimizers.legacy.Adam(learning_rate=self.lr_schedule)
        self.global_step = tf.Variable(0, dtype=tf.int64, trainable=False)

    #@tf.function
    def train_step(self, ebno_db, perturbation_variance):
        with tf.GradientTape() as tape:
            transmitter_loss, receiver_loss = self.model(self.batch_size, ebno_db, perturbation_variance)
            # Combine losses for a single gradient update
            # You can weight them if one is more important than the other
            total_loss = receiver_loss + transmitter_loss
        
        # Apply gradients to the trainable variables (constellation points)
        gradients = tape.gradient(total_loss, self.model.trainable_variables)
        # Compute gradient norm for logging
        grad_sq_sum = tf.constant(0.0, dtype=tf.float32)
        for g in gradients:
            if g is not None:
                grad_sq_sum += tf.reduce_sum(tf.square(tf.cast(g, tf.float32)))
        grad_norm = tf.sqrt(tf.maximum(grad_sq_sum, 1e-12))

        # Optional mild clipping for stability
        clipped_grads = [tf.clip_by_norm(g, 2.0) if g is not None else g for g in gradients]
        self.optimizer.apply_gradients(zip(clipped_grads, self.model.trainable_variables))
        
        # Advance global step
        self.global_step.assign_add(1)
        
        return receiver_loss, transmitter_loss, grad_norm

    def run_training(self):
        for i in range(self.num_iterations):
            # Curriculum: gradually increase SNR range during training
            progress = i / float(self.num_iterations)
            cur_min = self.ebno_db_min + 2.0 * progress            # 0.0  -> 2.0 dB
            cur_max = 6.0 + 4.0 * progress                         # 6.0  -> 10.0 dB
            ebno_db = tf.random.uniform([self.batch_size], cur_min, cur_max)
            
            # Anneal perturbation variance over time (start higher, end lower)
            pv = 0.02 * (1.0 - 0.8 * progress) + 0.005            # ~0.021 -> ~0.009
            perturbation_variance = tf.constant(pv, dtype=tf.float32)
            
            # Perform a single, unified training step
            bce, rl_loss, grad_norm = self.train_step(ebno_db, perturbation_variance)
            
            if i % 20 == 0:
                # Report current LR from schedule
                current_lr = self.lr_schedule(self.global_step)
                print(f'Iteration: {i:5d}/{self.num_iterations} | BCE: {bce.numpy():.4f} | RL: {rl_loss.numpy():.4f} | '
                      f'Grad||: {grad_norm.numpy():.3f} | LR: {current_lr.numpy():.5f} | '
                      f'Eb/No∈[{cur_min:.2f},{cur_max:.2f}] dB | PV: {pv:.4f}')
        

def create_mc_function(model):
    """Create a Monte Carlo function for sim_ber."""
    @tf.function
    def mc_fun(batch_size, ebno_db):
        # In evaluation, perturbation is zero
        input_bits, recovered_bits = model(batch_size, ebno_db, perturbation_variance=tf.constant(0.0))
        return input_bits, recovered_bits
    return mc_fun

if __name__ == "__main__":
    results = {
        'MODULATION': None,
        'CONFIG' : None,
        'BER' : None,
        'BLER' : None
    }
    
    

    # List of configurations to test
    configs = ['16qam.yaml','64qam.yaml','256qam.yaml']
    for configuration in configs:

        config = None
        with open(f'{CONFIG_PATH}{configuration}','r') as file:
            config = yaml.safe_load(file)
        print(config)
        MODEL_DIR = config['model_dir']
        model_train = MIMO_Fixed(config=config,training=True)

        trainer = Training(model_train, num_iterations=10000, batch_size=128, config=config)  # More iterations for 64-QAM
        trainer.run_training()
        
        model_train.save_weights(MODEL_DIR)


        model_test = MIMO_Fixed(config=config, training=False)

        model_test.load_weights(MODEL_DIR)
        

        mc_fun = create_mc_function(model_test)
        
        lower_bound = config['lower_bound']
        upper_bound = config['upper_bound']
        ebno_dbs = np.arange(lower_bound, upper_bound, 0.25)

        batch_size = 256
        num_target_block_errors = 1000 
        max_mc_iter = 1000

        # Run the simulation
        ber, bler = sim_ber(
            mc_fun,
            ebno_dbs=ebno_dbs,
            batch_size=batch_size,
            num_target_block_errors=num_target_block_errors,
            max_mc_iter=max_mc_iter,
            verbose=True
        )
        name = configuration.split('.')[0]
        results['MODULATION'] = name
        results['CONFIG'] = config
        results['BER'] = ber.numpy().tolist()
        results['BLER'] = bler.numpy().tolist()
        with open(f'{RESULTS_DIR}{name}_npa_results.yaml','w') as myfile:
            yaml.dump(results, myfile)

