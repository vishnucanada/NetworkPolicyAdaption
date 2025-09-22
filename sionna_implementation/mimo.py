import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Configure GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Import Sionna

import sionna
from sionna.phy import Block
from sionna.phy.utils import ebnodb2no, compute_ser, compute_ber, PlotBER
from sionna.phy.channel import FlatFadingChannel, KroneckerModel
from sionna.phy.channel.utils import exp_corr_mat
from sionna.phy.mimo import lmmse_equalizer
from sionna.phy.mapping import SymbolDemapper, Mapper, Demapper, BinarySource, QAMSource
from sionna.phy.fec.ldpc.encoding import LDPC5GEncoder
from sionna.phy.fec.ldpc.decoding import LDPC5GDecoder


# Set random seed for reproducibility
sionna.phy.config.seed = 42

class Model(Block):
    def __init__(self, spatial_corr=None):
        super().__init__()
        self.n = 1024
        self.k = 512
        self.coderate = self.k/self.n
        self.num_bits_per_symbol = 4
        self.num_tx_ant = 4
        self.num_rx_ant = 16
        self.binary_source = BinarySource()
        self.encoder = LDPC5GEncoder(self.k, self.n)
        self.mapper = Mapper("qam", self.num_bits_per_symbol)
        self.demapper = Demapper("app", "qam", self.num_bits_per_symbol)
        self.decoder = LDPC5GDecoder(self.encoder, hard_out=True)
        self.channel = FlatFadingChannel(self.num_tx_ant,
                                         self.num_rx_ant,
                                         spatial_corr=spatial_corr,
                                         add_awgn=True,
                                         return_channel=True)

    #@tf.function(jit_compile=True)
    def call(self, batch_size, ebno_db):
        print(f'Batch Size: {batch_size}')
        print(f'Number of Transmitters: {self.num_tx_ant}')
        print(f'Number of Recievers: {self.num_rx_ant}')

        print(f'ebno_db: {ebno_db.shape}')
        b = self.binary_source([batch_size, self.num_tx_ant, self.k])
        print(f'c (coded bits) Shape: {b.shape}')
        c = self.encoder(b)
        print(f'Encode shape: {c.shape}')
        x = self.mapper(c)
        print(f'Mapper (before) shape: {x.shape}')
        shape = tf.shape(x)
        x = tf.reshape(x, [-1, self.num_tx_ant])

        print(f'x Mapper (after) shape: {x.shape}')

        no = ebnodb2no(ebno_db, self.num_bits_per_symbol, self.coderate)
        no *= np.sqrt(self.num_rx_ant)

        print(f'NO {no.shape}')
        y, h = self.channel(x, no)
        print(f'Channel output :{y.shape} and {h.shape}')
        s = tf.complex(no*tf.eye(self.num_rx_ant, self.num_rx_ant), 0.0)

        print(f'Complex conversion: {s.shape}')
        x_hat, no_eff = lmmse_equalizer(y, h, s)

        print(f'LLMSE :{x_hat.shape} and {no_eff.shape}')
        x_hat = tf.reshape(x_hat, shape)
        no_eff = tf.reshape(no_eff, shape)

        llr = self.demapper(x_hat, no_eff)
        b_hat = self.decoder(llr)

        print(f'LLR shape {llr.shape}')
        exit()
        return b,  b_hat

def main():
    # Create BER plotter
    ber_plot = PlotBER()
    
    # Simulate uncorrelated channel
    #model1 = Model()
    #print("Simulating uncorrelated channel...")
    #ber_plot.simulate(model1,
    #        np.arange(-2.5, 0.25, 0.25),
    #        batch_size=4096,
    #        max_mc_iter=1000,
    #        num_target_block_errors=100,
    #        legend="Uncorrelated",
    #        show_fig=False)
    
    # Simulate correlated channel
    r_tx = exp_corr_mat(0.4, 4)
    r_rx = exp_corr_mat(0.7, 16)
    model2 = Model(KroneckerModel(r_tx, r_rx))
    print("Simulating correlated channel...")
    ber_plot.simulate(model2,
            np.arange(4.0, 8.0, 0.5),
            batch_size=128,
            max_mc_iter=1000,
            num_target_block_errors=200,
            legend="Kronecker model")
    
    # Show the plot
    plt.show()

if __name__ == "__main__":
    main()