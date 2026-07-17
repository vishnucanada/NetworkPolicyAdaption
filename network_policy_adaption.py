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

tf.random.set_seed(1)
np.random.seed(1)

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # 0=INFO, 1=WARNING, 2=ERROR, 3=FATAL

class CNNConstellationLayer(tf.keras.layers.Layer):
    """Enhanced CNN-based constellation layer with proper complex number handling."""
    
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
            units=self.grid_size * self.grid_size * 2,
            kernel_initializer='he_normal',
            kernel_regularizer=kernel_regularizer,
            use_bias=False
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
        
        # Global Average Pooling instead of Flatten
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
        
        # FIXED: Use real-valued parameters that affect complex constellation points
        self.scale_real = self.add_weight(
            name='scale_real',
            shape=(1,),
            initializer=tf.constant_initializer(1.0),
            trainable=True,
            constraint=tf.keras.constraints.NonNeg()
        )
        self.scale_imag = self.add_weight(
            name='scale_imag',
            shape=(1,),
            initializer=tf.constant_initializer(1.0),
            trainable=True,
            constraint=tf.keras.constraints.NonNeg()
        )
        self.bias_real = self.add_weight(
            name='bias_real',
            shape=(1,),
            initializer='zeros',
            trainable=True
        )
        self.bias_imag = self.add_weight(
            name='bias_imag',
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
        
        # FIXED: Separate real and imaginary parts for constellation points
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
    
    def residual_block(self, x, training=False):
        """Residual block with skip connection."""
        if self.use_residual:
            residual = self.res_conv(x)
            
        # First conv + BN + activation
        x = self.conv1(x)
        x = self.bn2(x, training=training)
        x = tf.nn.leaky_relu(x, alpha=0.1)
        x = self.dropout2(x, training=training)
        
        # Second conv + BN
        x = self.conv2(x)
        x = self.bn3(x, training=training)
        
        # Add residual connection if enabled
        if self.use_residual:
            x = x + residual
        
        x = tf.nn.leaky_relu(x, alpha=0.1)
        return x
    
    def call(self, inputs, training=False):
        """Enhanced forward pass with proper gradient flow."""
        # Get current constellation points
        constellation_points = tf.complex(self.constellation_real, self.constellation_imag)
        
        if inputs is None:
            return constellation_points
        
        batch_size = tf.shape(inputs)[0]
        
        # Enhanced initial processing
        x = self.dense1(inputs)
        x = self.bn1(x, training=training)
        x = tf.nn.leaky_relu(x, alpha=0.1)
        x = self.dropout1(x, training=training)
        
        # Reshape for CNN
        x = self.reshape(x)
        
        # Process through enhanced CNN with residuals
        x = self.residual_block(x, training=training)
        x = self.dropout3(x, training=training)
        
        x = self.gap(x)
        
        # Separate real and imaginary processing
        real_part = self.dense_real(x)
        imag_part = self.dense_imag(x)
        
        # Apply scale and bias using real-valued parameters
        real_part = real_part * self.scale_real + self.bias_real
        imag_part = imag_part * self.scale_imag + self.bias_imag
        
        # Combine to complex numbers
        constellation_updates = tf.complex(real_part, imag_part)
        
        # Power normalization
        avg_power = tf.reduce_mean(tf.square(tf.abs(constellation_updates)), axis=1, keepdims=True)
        constellation_updates = constellation_updates / tf.sqrt(tf.maximum(avg_power, 1e-8)) * self.power_constraint
        
        # FIXED: Update trainable constellation points during training
        if training:
            update = tf.reduce_mean(constellation_updates, axis=0)
            update_real = tf.math.real(update)
            update_imag = tf.math.imag(update)
            
            # Use exponential moving average for stability
            self.constellation_real.assign(0.99 * self.constellation_real + 0.01 * update_real)
            self.constellation_imag.assign(0.99 * self.constellation_imag + 0.01 * update_imag)
        
        return constellation_points
    
    @property
    def points(self):
        """Return the current constellation points."""
        return tf.complex(self.constellation_real, self.constellation_imag)

class MIMO_Fixed(tf.keras.Model):
    """Fixed version of the MIMO model using LMMSE equalizer."""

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
        
        # Constellation setup with CNN-based processing
        qam_points = Constellation("qam", self.num_bits_per_symbol).points
        
        # Initialize with QAM points but learn a better constellation
        self.constellation_layer = CNNConstellationLayer(
            num_bits_per_symbol=self.num_bits_per_symbol,
            initial_points=qam_points,
            filters=64,
            kernel_size=3,
            name='cnn_constellation'
        )
        
        # FIXED: Build the layer immediately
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
            # Generate information bits for the entire batch
            input_bits = self.binary_source([batch_size, self.information_bits])
            # Encode them
            encoded_bits = self.encoder(input_bits)
            # Reshape to distribute across antennas
            symbols_per_antenna = self.codeword_length_bits // self.num_transmitter_antennas
            encoded_bits = tf.reshape(encoded_bits, [batch_size, self.num_transmitter_antennas, symbols_per_antenna])
            # Also reshape input_bits for return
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
        
        # Apply LMMSE equalization
        cleaned_signal_flat, _ = lmmse_equalizer(received_signal, channel_response, noise_covariance_matrix)
        
        # Reshape back
        cleaned_signal = tf.reshape(cleaned_signal_flat, [batch_size_tensor, num_symbols, self.num_transmitter_antennas])
        cleaned_signal = tf.transpose(cleaned_signal, [0, 2, 1])
        cleaned_signal = tf.cast(cleaned_signal, tf.complex64)

        # Step 8: Demapping
        log_likelihood_ratio = self.demapper(cleaned_signal, noise_level_scalar)

        if self.training_mode:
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
            
            # Reshape radio_waves to match radio_perturbed format
            radio_waves_transposed = tf.transpose(radio_waves, [0, 2, 1])
            radio_waves_reshaped = tf.reshape(radio_waves_transposed, [-1, self.num_transmitter_antennas])
            perturbation = radio_perturbed - radio_waves_reshaped

            # FIXED: Properly handle complex perturbation loss
            perturbation_power = tf.square(tf.math.real(perturbation)) + tf.square(tf.math.imag(perturbation))
            transmitter_loss = - binary_cross_entropy * perturbation_power / self.rl_perturbation_variance
            transmitter_loss = tf.reduce_mean(transmitter_loss)

            return transmitter_loss, receiver_loss
        else:
            # Evaluation mode - decode and return bits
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
        
        # Learning-rate schedule for stability
        self.initial_lr = 1e-2  # Reduced initial learning rate
        self.lr_schedule = tf.keras.optimizers.schedules.PolynomialDecay(
            initial_learning_rate=self.initial_lr,
            decay_steps=num_iterations,
            end_learning_rate=1e-4,
            power=0.9
        )
        self.optimizer = tf.keras.optimizers.legacy.Adam(learning_rate=self.lr_schedule)
        self.global_step = tf.Variable(0, dtype=tf.int64, trainable=False)

    #@tf.function
    def train_step(self, ebno_db, perturbation_variance):
        with tf.GradientTape() as tape:
            transmitter_loss, receiver_loss = self.model(self.batch_size, ebno_db, perturbation_variance, training=True)
            total_loss = receiver_loss + transmitter_loss
        
        # Apply gradients to the trainable variables
        gradients = tape.gradient(total_loss, self.model.trainable_variables)
        
        # FIXED: Compute gradient norm properly
        grad_sq_sum = tf.constant(0.0, dtype=tf.float32)
        for g in gradients:
            if g is not None:
                # All gradients should be real now
                grad_sq_sum += tf.reduce_sum(tf.square(g))
        grad_norm = tf.sqrt(tf.maximum(grad_sq_sum, 1e-12))

        # Clip gradients for stability
        clipped_grads = [tf.clip_by_norm(g, 1.0) if g is not None else g for g in gradients]
        
        # Apply gradients
        self.optimizer.apply_gradients(zip(clipped_grads, self.model.trainable_variables))
        
        # Advance global step
        self.global_step.assign_add(1)
        
        return receiver_loss, transmitter_loss, grad_norm

    def run_training(self):
        for i in range(self.num_iterations):
            # Curriculum: gradually increase SNR range during training
            progress = i / float(self.num_iterations)
            cur_min = self.ebno_db_min + 2.0 * progress
            cur_max = 6.0 + 4.0 * progress
            ebno_db = tf.random.uniform([self.batch_size], cur_min, cur_max)
            
            # Anneal perturbation variance over time
            pv = 0.02 * (1.0 - 0.8 * progress) + 0.005
            perturbation_variance = tf.constant(pv, dtype=tf.float32)
            
            # Perform training step
            bce, rl_loss, grad_norm = self.train_step(ebno_db, perturbation_variance)
            
            if i % 20 == 0:
                # Report progress
                current_lr = self.lr_schedule(self.global_step)
                print(f'Iteration: {i:5d}/{self.num_iterations} | BCE: {bce.numpy():.4f} | RL: {rl_loss.numpy():.4f} | '
                      f'Grad||: {grad_norm.numpy():.3f} | LR: {current_lr.numpy():.5f} | '
                      f'Eb/No∈[{cur_min:.2f},{cur_max:.2f}] dB | PV: {pv:.4f}')

def create_mc_function(model):
    """Create a Monte Carlo function for sim_ber."""
    @tf.function
    def mc_fun(batch_size, ebno_db):
        # In evaluation, perturbation is zero
        input_bits, recovered_bits, llr = model(batch_size, ebno_db, perturbation_variance=tf.constant(0.0))
        return input_bits, recovered_bits, llr
    return mc_fun

if __name__ == "__main__":
    results = {
        'MODULATION': None,
        'CONFIG' : None,
        'BER' : None,
        'BLER' : None
    }
    
    # List of configurations to test
    configs = ['64qam.yaml']
    for configuration in configs:

        config = None
        with open(f'{CONFIG_PATH}{configuration}','r') as file:
            config = yaml.safe_load(file)
        print(config)
        MODEL_DIR = config['model_dir']
        model_train = MIMO_Fixed(config=config,training=True)

        trainer = Training(model_train, num_iterations=1000, batch_size=64, config=config)
        trainer.run_training()
        
        model_train.save_weights(MODEL_DIR)

        model_test = MIMO_Fixed(config=config, training=False)
        model_test.load_weights(MODEL_DIR)
        
        mc_fun = create_mc_function(model_test)

        batch_size = 32
        num_target_block_errors = 1000
        max_mc_iter = 1000

        lower_bound = config['lower_bound']
        upper_bound = config['upper_bound']
        ebno_dbs = np.arange(lower_bound, upper_bound, 0.25)

        input_bits, recovered_bits, llrs = mc_fun(batch_size, ebno_dbs)

       
        # --- REPLACE THIS SECTION IN YOUR PARENT CODE ---
        # Remove:
        # input_bits, recovered_bits, llrs = mc_fun(batch_size, ebno_dbs)
        # np.save(...)

        # --- WITH THIS ---
        all_input_bits = []
        all_llrs = []

        # Collect data across multiple Eb/No and many batches
        ebno_dbs = np.arange(config['lower_bound'], config['upper_bound'], 0.5)  # e.g., [2.0, 2.5, ..., 6.5]
        num_batches_per_ebno = 100  # 100 * 32 = 3200 samples per Eb/No
        total_samples = 0

        for ebno in ebno_dbs:
            print(f"Collecting data at Eb/No = {ebno} dB...")
            for _ in range(num_batches_per_ebno):
                # Call mc_fun with a SCALAR ebno_db, not array!
                inp, rec, llr = mc_fun(batch_size, tf.constant(ebno, dtype=tf.float32))
                all_input_bits.append(inp.numpy())
                all_llrs.append(llr.numpy())
                total_samples += batch_size

        print(f"✅ Collected {total_samples} samples across {len(ebno_dbs)} Eb/No points.")

        # Concatenate and save
        input_bits_cat = np.concatenate(all_input_bits, axis=0)  # [N, num_tx, k_per_tx]
        llrs_cat = np.concatenate(all_llrs, axis=0)              # [N, n]

        np.save(os.path.join(RESULTS_DIR, "teacher_input_bits.npy"), input_bits_cat)
        np.save(os.path.join(RESULTS_DIR, "teacher_llrs.npy"), llrs_cat)
        print(f"Saved shapes: input_bits={input_bits_cat.shape}, llrs={llrs_cat.shape}")
         # Save soft labels for student
        

        """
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
        """