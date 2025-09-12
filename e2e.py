import os
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import Layer, Dense
import numpy as np
import pickle


import sionna.phy

from sionna.phy import Block
from sionna.phy.channel import AWGN
from sionna.phy.utils import ebnodb2no, log10, expand_to_rank
from sionna.phy.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder
from sionna.phy.mapping import Mapper, Demapper, Constellation, BinarySource
from sionna.phy.utils import sim_ber

# Parameters
sionna.phy.config.seed = 42
ebno_db_min, ebno_db_max = 4.0, 8.0
num_bits_per_symbol = 6
coderate = 0.5
n = 1500
num_symbols_per_codeword = n // num_bits_per_symbol
k = int(n * coderate)
training_batch_size = tf.constant(128, tf.int32)
num_training_iterations_conventional = 10000
num_training_iterations_rl_alt = 7000
num_training_iterations_rl_finetuning = 3000
rl_perturbation_var = 0.01
model_weights_path_conventional = "awgn_autoencoder_weights_conventional_training"
model_weights_path_rl = "awgn_autoencoder_weights_rl_training"
results_filename = "awgn_autoencoder_results"

# Neural Demapper
class NeuralDemapper(Layer):
    def __init__(self):
        super().__init__()
        self._dense_1 = Dense(128, activation='relu')
        self._dense_2 = Dense(128, activation='relu')
        self._dense_3 = Dense(num_bits_per_symbol)

    def call(self, y, no):
        no_db = log10(no)
        no_db = tf.tile(no_db, [1, num_symbols_per_codeword])
        z = tf.stack([tf.math.real(y), tf.math.imag(y), no_db], axis=2)
        llr = self._dense_1(z)
        llr = self._dense_2(llr)
        return self._dense_3(llr)

# Conventional training system
class E2ESystemConventionalTraining(Model):
    def __init__(self, training):
        super().__init__()
        self._training = training
        self._binary_source = BinarySource()
        if not training:
            self._encoder = LDPC5GEncoder(k, n, num_bits_per_symbol)
        qam_points = Constellation("qam", num_bits_per_symbol).points
        self.constellation = Constellation("custom", num_bits_per_symbol,
                                           points=qam_points, normalize=True, center=True)
        self.points_r = self.add_weight(shape=qam_points.shape, initializer="zeros")
        self.points_i = self.add_weight(shape=qam_points.shape, initializer="zeros")
        self.points_r.assign(tf.math.real(qam_points))
        self.points_i.assign(tf.math.imag(qam_points))
        self._mapper = Mapper(constellation=self.constellation)
        self._channel = AWGN()
        self._demapper = NeuralDemapper()
        if not training:
            self._decoder = LDPC5GDecoder(self._encoder, hard_out=True)
        if training:
            self._bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)

    def call(self, batch_size, ebno_db):
        points = tf.complex(self.points_r, self.points_i)
        self.constellation.points = points
        if len(ebno_db.shape) == 0: ebno_db = tf.fill([batch_size], ebno_db)
        no = ebnodb2no(ebno_db, num_bits_per_symbol, coderate)
        no = expand_to_rank(no, 2)
        if self._training:
            c = self._binary_source([batch_size, n])
        else:
            b = self._binary_source([batch_size, k])
            c = self._encoder(b)
        x = self._mapper(c)
        y = self._channel(x, no)
        llr = self._demapper(y, no)
        llr = tf.reshape(llr, [batch_size, n])
        if self._training:
            return self._bce(c, llr)
        else:
            b_hat = self._decoder(llr)
            return b, b_hat

def conventional_training(model):
    optimizer = tf.keras.optimizers.Adam()
    @tf.function(jit_compile=True)
    def train_step():
        ebno_db = tf.random.uniform([training_batch_size], ebno_db_min, ebno_db_max)
        with tf.GradientTape() as tape:
            loss = model(training_batch_size, ebno_db)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss
    for i in range(num_training_iterations_conventional):
        loss = train_step()
        if i % 100 == 0:
            print(f"Iteration {i}/{num_training_iterations_conventional} BCE: {loss.numpy():.4f}", end='\r')

# RL-based training system
class E2ESystemRLTraining(Model):
    def __init__(self, training):
        super().__init__()
        self._training = training
        self._binary_source = BinarySource()
        if not training:
            self._encoder = LDPC5GEncoder(k, n, num_bits_per_symbol)
        qam_points = Constellation("qam", num_bits_per_symbol).points
        self.constellation = Constellation("custom", num_bits_per_symbol,
                                           points=qam_points, normalize=True, center=True)
        self.points_r = self.add_weight(shape=qam_points.shape, initializer="zeros")
        self.points_i = self.add_weight(shape=qam_points.shape, initializer="zeros")
        self.points_r.assign(tf.math.real(qam_points))
        self.points_i.assign(tf.math.imag(qam_points))
        self._mapper = Mapper(constellation=self.constellation)
        self._channel = AWGN()
        self._demapper = NeuralDemapper()
        if not training:
            self._decoder = LDPC5GDecoder(self._encoder, hard_out=True)

    def call(self, batch_size, ebno_db, perturbation_variance=tf.constant(0.0)):
        print(f"batch_size: {batch_size}")
        print(f"ebno_db: {ebno_db.shape} {ebno_db.dtype} {ebno_db.numpy() if hasattr(ebno_db, 'numpy') else ebno_db}")

        if len(ebno_db.shape) == 0:
            ebno_db = tf.fill([batch_size], ebno_db)
        print(f"ebno_db after fill: {ebno_db.shape}")

        no = ebnodb2no(ebno_db, num_bits_per_symbol, coderate)
        print(f"no: {no.shape}")

        no = expand_to_rank(no, 2)
        print(f"no after expand: {no.shape}")

        if self._training:
            c = self._binary_source([batch_size, n])
            print(f"c (coded bits): {c.shape}")
        else:
            b = self._binary_source([batch_size, k])
            print(f"b (info bits): {b.shape}")
            c = self._encoder(b)
            print(f"c (coded bits): {c.shape}")

        points = tf.complex(self.points_r, self.points_i)
        print(f"points (constellation): {points.shape}")

        self.constellation.points = points

        x = self._mapper(c)
        print(f"x (mapped symbols): {x.shape}")

        epsilon_r = tf.random.normal(tf.shape(x)) * tf.sqrt(0.5 * perturbation_variance)
        epsilon_i = tf.random.normal(tf.shape(x)) * tf.sqrt(0.5 * perturbation_variance)
        print(f"epsilon_r: {epsilon_r.shape}, epsilon_i: {epsilon_i.shape}")

        epsilon = tf.complex(epsilon_r, epsilon_i)
        print(f"epsilon (complex): {epsilon.shape}")

        x_p = x + epsilon
        print(f"x_p (perturbed symbols): {x_p.shape}")

        y = self._channel(x_p, no)
        print(f"y (received symbols): {y.shape}")

        y = tf.stop_gradient(y)
        llr = self._demapper(y, no)
        print(f"llr (log-likelihood ratios): {llr.shape}")

        if self._training:
            c_reshaped = tf.reshape(c, [-1, num_symbols_per_codeword, num_bits_per_symbol])
            print(f"c_reshaped: {c_reshaped.shape}")

            bce = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(c_reshaped, llr), axis=2)
            print(f"bce (cross-entropy): {bce.shape}")

            rx_loss = tf.reduce_mean(bce)
            print(f"rx_loss: {rx_loss.shape}")

            bce = tf.stop_gradient(bce)
            x_p = tf.stop_gradient(x_p)
            p = x_p - x
            print(f"p (perturbation diff): {p.shape}")

            tx_loss = tf.square(tf.math.real(p)) + tf.square(tf.math.imag(p))
            print(f"tx_loss (pre-weight): {tx_loss.shape}")

            tx_loss = -bce * tx_loss / rl_perturbation_var
            print(f"tx_loss (weighted): {tx_loss.shape}")

            tx_loss = tf.reduce_mean(tx_loss)
            print(f"tx_loss (final): {tx_loss.shape}")

            exit()
            return tx_loss, rx_loss
        else:
            llr = tf.reshape(llr, [-1, n])
            print(f"llr (reshaped): {llr.shape}")
            b_hat = self._decoder(llr)
            print(f"b_hat (decoded bits): {b_hat.shape}")
            return b, b_hat
        

def rl_based_training(model):
    optimizer_tx = tf.keras.optimizers.Adam()
    optimizer_rx = tf.keras.optimizers.Adam()

    #@tf.function(jit_compile=True)
    def train_tx():
        ebno_db = tf.random.uniform([training_batch_size], ebno_db_min, ebno_db_max)
        with tf.GradientTape() as tape:
            tx_loss, _ = model(training_batch_size, ebno_db, tf.constant(rl_perturbation_var))
        grads = tape.gradient(tx_loss, tape.watched_variables(), unconnected_gradients=tf.UnconnectedGradients.ZERO)
        optimizer_tx.apply_gradients(zip(grads, tape.watched_variables()))

    #@tf.function(jit_compile=True)
    def train_rx():
        ebno_db = tf.random.uniform([training_batch_size], ebno_db_min, ebno_db_max)
        with tf.GradientTape() as tape:
            _, rx_loss = model(training_batch_size, ebno_db)
        grads = tape.gradient(rx_loss, tape.watched_variables(), unconnected_gradients=tf.UnconnectedGradients.ZERO)
        optimizer_rx.apply_gradients(zip(grads, tape.watched_variables()))
        return rx_loss

    for i in range(num_training_iterations_rl_alt):
        for _ in range(10):
            rx_loss = train_rx()
        train_tx()
        if i % 100 == 0:
            print(f"Iteration {i}/{num_training_iterations_rl_alt} BCE {rx_loss.numpy():.4f}", end='\r')
    print()
    print('Receiver fine-tuning...')
    for i in range(num_training_iterations_rl_finetuning):
        rx_loss = train_rx()
        if i % 100 == 0:
            print(f"Iteration {i}/{num_training_iterations_rl_finetuning} BCE {rx_loss.numpy():.4f}", end='\r')

# Baseline
class Baseline(Model):
    def __init__(self):
        super().__init__()
        self._binary_source = BinarySource()
        self._encoder = LDPC5GEncoder(k, n, num_bits_per_symbol)
        self.constellation = Constellation("qam", num_bits_per_symbol, trainable=False)
        self._mapper = Mapper(constellation=self.constellation)
        self._channel = AWGN()
        self._demapper = Demapper("app", constellation=self.constellation)
        self._decoder = LDPC5GDecoder(self._encoder, hard_out=True)
    
    def call(self, batch_size, ebno_db):
        if len(ebno_db.shape) == 0:
            ebno_db = tf.fill([batch_size], ebno_db)
        no = ebnodb2no(ebno_db, num_bits_per_symbol, coderate)
        no = expand_to_rank(no, 2)
        b = self._binary_source([batch_size, k])
        c = self._encoder(b)
        x = self._mapper(c)
        y = self._channel(x, no)
        llr = self._demapper(y, no)
        b_hat = self._decoder(llr)
        return b, b_hat

def load_weights(model, model_weights_path):
    model(tf.cast(1, tf.int32), tf.constant(10.0, tf.float32))
    with open(model_weights_path, 'rb') as f:
        weights = pickle.load(f)
    model.set_weights(weights)
    points = tf.complex(model.points_r, model.points_i)
    model.constellation.points = points

def save_weights(model, model_weights_path):
    weights = model.get_weights()
    with open(model_weights_path, 'wb') as f:
        pickle.dump(weights, f)

def evaluate():
    ebno_dbs = np.arange(ebno_db_min, ebno_db_max, 0.5)
    BLER = {}

    baseline = Baseline()
    _, bler_baseline = sim_ber(baseline, ebno_dbs, batch_size=128,
                               num_target_block_errors=1000, max_mc_iter=1000, graph_mode="xla")
    BLER['baseline'] = bler_baseline.numpy()
    
    conv_model = E2ESystemConventionalTraining(training=False)
    load_weights(conv_model, model_weights_path_conventional)
    _, bler_conv = sim_ber(conv_model, ebno_dbs, batch_size=128,
                          num_target_block_errors=1000, max_mc_iter=1000, graph_mode="xla")
    BLER['autoencoder-conv'] = bler_conv.numpy()

    rl_model = E2ESystemRLTraining(training=False)
    load_weights(rl_model, model_weights_path_rl)
    _, bler_rl = sim_ber(rl_model, ebno_dbs, batch_size=128,
                         num_target_block_errors=1000, max_mc_iter=1000, graph_mode="xla")
    BLER['autoencoder-rl'] = bler_rl.numpy()

    with open(results_filename, 'wb') as f:
        pickle.dump((ebno_dbs, BLER), f)

if __name__ == "__main__":
    # Conventional Training
    #model_conv = E2ESystemConventionalTraining(training=True)
    #conventional_training(model_conv)
    #save_weights(model_conv, model_weights_path_conventional)

    # RL-based Training
    model_rl = E2ESystemRLTraining(training=True)
    rl_based_training(model_rl)
    save_weights(model_rl, model_weights_path_rl)

    # Evaluation
    evaluate()
