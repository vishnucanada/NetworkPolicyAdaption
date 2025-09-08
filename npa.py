import os
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import Layer, Dense
import numpy as np
import pickle
from dotenv import load_dotenv

import sionna.phy
from sionna.phy.channel import AWGN
from sionna.phy.utils import ebnodb2no, log10, expand_to_rank
from sionna.phy.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder
from sionna.phy.mapping import Mapper, Demapper, Constellation, BinarySource
from sionna.phy.utils import sim_ber

load_dotenv()
if os.getenv("CUDA_VISIBLE_DEVICES") is None: os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
gpus = tf.config.list_physical_devices('GPU')
if gpus: tf.config.experimental.set_memory_growth(gpus[0], True)
tf.get_logger().setLevel('ERROR')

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

models_dir = os.getenv('MODEL_DIR')

# MIMO
num_tx = 5
num_rx = 5


class MultiSystem(Model):
    
    def __init__(self,params):
        super(MultiSystem, self).__init__()
        self.num_tx = params['num_tx']
        self.num_rx = params['num_rx']
        self.training = params['training']
        self.source = params['source']
        self.encoder = params['encoder']
        self.constellation = params['constellation']
        self.mapper = params['mapper']
        self.channel = params['channel']
        self.demapper = params['demapper']
        self.detector = params['detector']
        self.decoder = params['decoder']
    
    def call(self, batch_size, ebno_db):
        if len(ebno_db.shape) == 0:
            ebno_db = tf.fill([batch_size], ebno_db)
        no = ebnodb2no(ebno_db, num_bits_per_symbol, coderate)
        no = expand_to_rank(no, 2)
        for i in range(self.num_tx):
            b = self.source([batch_size, k])
            c = self.encoder(b)
            x = self.mapper(c)

            y = self.channel(x,no)
            llr = self.demapper(y, no)
            b_hat = self.decoder(llr)
        
        return b, b_hat

encoder = LDPC5GEncoder(k, n, num_bits_per_symbol) 
constellation = Constellation("qam", num_bits_per_symbol, trainable=False)
mappers = Mapper(constellation=constellation)
decoder = LDPC5GDecoder(encoder, hard_out=True)


parameters = {
    'num_tx' : num_tx,
    'num_rx' : num_rx,
    'training' : True,
    'source' : BinarySource(),
    'encoder' : encoder,
    'constellation': constellation,
    'mapper' :  mappers,
    'channel' : AWGN(),
    'demapper' : Demapper("app", constellation=constellation),
    'decoder' : decoder
}


baseline = MultiSystem(parameters)

ebno_dbs = np.arange(ebno_db_min, ebno_db_max, 0.5)

_, bler_baseline = sim_ber(baseline, ebno_dbs, batch_size=128,
                               num_target_block_errors=1000, max_mc_iter=1000, graph_mode="xla")
print(bler_baseline)