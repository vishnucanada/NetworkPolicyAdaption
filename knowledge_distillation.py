import os
import tensorflow as tf
import numpy as np
import yaml
from dotenv import load_dotenv
from sionna.phy.utils import sim_ber
from network_policy_adaption import MIMO_Fixed, create_mc_function

load_dotenv()
CONFIG_PATH = os.environ.get('CONFIG_DIR')
RESULTS_DIR = os.environ.get('RESULTS_DIR')
tf.get_logger().setLevel('ERROR')  # Options: DEBUG, INFO, WARNING, ERROR, FATAL

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # 0=INFO, 1=WARNING, 2=ERROR, 3=FATAL
def generate_all_bits(num_bits):
    """Generate all possible bit sequences of length num_bits."""
    num_samples = 2**num_bits
    bits = np.array([list(np.binary_repr(i, width=num_bits)) 
                     for i in range(num_samples)], dtype=np.float32)
    return bits

class MLPStudent(tf.keras.Model):
    def __init__(self, num_bits_per_symbol, hidden_units=[2048, 1024, 512, 256], dropout_rate=0.2):
        super().__init__()
        self.num_bits = num_bits_per_symbol
        self.hidden_units = hidden_units

        self.input_proj = tf.keras.layers.Dense(hidden_units[0], activation=None)
        self.input_norm = tf.keras.layers.LayerNormalization()

        self.blocks = []
        for i, units in enumerate(hidden_units):
            block = {}
            block['dense'] = tf.keras.layers.Dense(units, activation=None)
            block['norm'] = tf.keras.layers.LayerNormalization()
            block['activation'] = tf.keras.layers.Activation('swish')
            block['dropout'] = tf.keras.layers.Dropout(dropout_rate) if dropout_rate > 0 else None
            block['res_proj'] = tf.keras.layers.Dense(units, activation=None) if i > 0 else None
            self.blocks.append(block)

        self.out_dense = tf.keras.layers.Dense(256, activation='swish')
        self.out_norm = tf.keras.layers.LayerNormalization()
        self.out_layer = tf.keras.layers.Dense(2, activation=None)

    def call(self, x, training=False):
        x = tf.cast(x, tf.float32)
        x = 2.0 * x - 1.0

        x = self.input_proj(x)
        x = self.input_norm(x)

        for block in self.blocks:
            residual = x
            x = block['dense'](x)
            x = block['norm'](x)
            x = block['activation'](x)
            if block['dropout'] is not None:
                x = block['dropout'](x, training=training)
            if block['res_proj'] is not None:
                residual = block['res_proj'](residual)
            x = x + residual

        x = self.out_dense(x)
        x = self.out_norm(x)
        x = self.out_layer(x)

        # Normalize to unit power
        power = tf.reduce_mean(tf.reduce_sum(x**2, axis=1))
        x = x / tf.sqrt(power + 1e-12)
        return x

def enhanced_loss(y_true, y_pred, alpha=0.5, beta=0.5, gamma=0.1):
    """Multi-objective loss with power, distance, and angular alignment."""
    y_true_c = tf.complex(y_true[:, 0], y_true[:, 1])
    y_pred_c = tf.complex(y_pred[:, 0], y_pred[:, 1])

    # MSE
    mse = tf.reduce_mean(tf.abs(y_true_c - y_pred_c)**2)

    # Power loss
    power_loss = tf.square(tf.reduce_mean(tf.abs(y_pred_c)**2) - tf.reduce_mean(tf.abs(y_true_c)**2))

    # Distance preservation
    batch_size = tf.shape(y_pred_c)[0]
    min_dist_loss = 0.0
    if batch_size > 1:
        dists_true = tf.abs(y_true_c[:, None] - y_true_c[None, :])
        dists_pred = tf.abs(y_pred_c[:, None] - y_pred_c[None, :])
        mask = 1.0 - tf.eye(batch_size)
        min_dist_loss = tf.reduce_mean(tf.square(dists_true*mask - dists_pred*mask))

    # Cosine similarity for angular alignment
    y_true_norm = y_true_c / tf.cast(tf.abs(y_true_c) + 1e-12, y_true_c.dtype)
    y_pred_norm = y_pred_c / tf.cast(tf.abs(y_pred_c) + 1e-12, y_pred_c.dtype)
    cos_loss = 1.0 - tf.reduce_mean(tf.math.real(y_true_norm * tf.math.conj(y_pred_norm)))

    total_loss = mse + alpha * power_loss + beta * min_dist_loss + gamma * cos_loss
    return total_loss, mse, power_loss, min_dist_loss, cos_loss


# -----------------------------
# Student as constellation layer
# -----------------------------
class StudentConstellationLayer(tf.keras.layers.Layer):
    def __init__(self, student_model, num_bits_per_symbol):
        super().__init__()
        self.student = student_model
        self.num_bits_per_symbol = num_bits_per_symbol
        self.all_bits = tf.constant(generate_all_bits(num_bits_per_symbol), dtype=tf.float32)

    @property
    def points(self):
        pred = self.student(self.all_bits, training=False)
        return tf.complex(pred[:, 0], pred[:, 1])

    def call(self, inputs):
        pred = self.student(inputs, training=False)
        return tf.complex(pred[:, 0], pred[:, 1])

# -----------------------------
# Enhanced loss function
# -----------------------------
def train_student(teacher_model, num_bits_per_symbol, epochs=1000, batch_size=64,
                  patience=300, hidden_units=[2048, 1024, 512, 256], dropout_rate=0.2):
    teacher_constellation = teacher_model.constellation_layer.points.numpy()
    teacher_targets = np.stack([np.real(teacher_constellation), np.imag(teacher_constellation)], axis=1)

    bit_inputs = generate_all_bits(num_bits_per_symbol)
    dataset = tf.data.Dataset.from_tensor_slices((bit_inputs, teacher_targets))
    dataset = dataset.shuffle(2**num_bits_per_symbol).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    student = MLPStudent(num_bits_per_symbol, hidden_units=hidden_units, dropout_rate=dropout_rate)

    lr_schedule = tf.keras.optimizers.schedules.CosineDecayRestarts(
        initial_learning_rate=1e-3,
        first_decay_steps=100,
        t_mul=2.0,
        m_mul=0.9,
        alpha=1e-4
    )

    optimizer = tf.keras.optimizers.legacy.Adam(
        learning_rate=lr_schedule,
        decay=1e-5
    )

    best_loss = float('inf')
    patience_counter = 0
    best_weights = None

    print(f"Training student MLP up to {epochs} epochs...")

    for epoch in range(epochs):
        epoch_loss = 0.0
        epoch_mse = 0.0
        epoch_power = 0.0
        epoch_dist = 0.0
        epoch_cos = 0.0
        num_batches = 0
        
        for batch_bits, batch_targets in dataset:
            with tf.GradientTape() as tape:
                pred = student(batch_bits, training=True)
                loss, mse, power_loss, dist_loss, cos_loss = enhanced_loss(batch_targets, pred)
            
            grads = tape.gradient(loss, student.trainable_variables)
            grads, _ = tf.clip_by_global_norm(grads, 1.0)
            optimizer.apply_gradients(zip(grads, student.trainable_variables))
            
            epoch_loss += loss.numpy()
            epoch_mse += mse.numpy()
            epoch_power += power_loss.numpy()
            epoch_dist += dist_loss.numpy()
            epoch_cos += cos_loss.numpy()
            num_batches += 1
        
        epoch_loss /= num_batches
        epoch_mse /= num_batches
        epoch_power /= num_batches
        epoch_dist /= num_batches
        epoch_cos /= num_batches
        
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            patience_counter = 0
            best_weights = student.get_weights()
        else:
            patience_counter += 1

        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.6f} "
                f"(MSE: {epoch_mse:.6f}, Power: {epoch_power:.6f}, Dist: {epoch_dist:.6f}, Cos: {epoch_cos:.6f}) "
                f"- Patience: {patience_counter}/{patience}")
        
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    if best_weights is not None:
        student.set_weights(best_weights)
        print(f"✅ Restored best weights (loss: {best_loss:.6f})")
    
    return student


# -----------------------------
# Evaluate student
# -----------------------------
def evaluate_student(student, teacher_model, num_bits_per_symbol):
    print("\n" + "="*60)
    print("EVALUATION METRICS")
    print("="*60)
    
    all_bits = generate_all_bits(num_bits_per_symbol)
    teacher_points = teacher_model.constellation_layer.points.numpy()
    student_pred = student(all_bits, training=False)
    student_points = tf.complex(student_pred[:,0], student_pred[:,1]).numpy()
    
    errors = np.sum(np.abs(teacher_points - student_points) > 0.01)
    ser = errors / len(teacher_points)
    mse = np.mean(np.abs(teacher_points - student_points)**2)
    power_teacher = np.mean(np.abs(teacher_points)**2)
    power_student = np.mean(np.abs(student_points)**2)
    power_diff = np.abs(power_teacher - power_student)
    
    eye_mask = 1e10 * np.eye(len(teacher_points))
    min_dist_teacher = np.min(np.abs(teacher_points[:, None] - teacher_points[None, :]) + eye_mask)
    min_dist_student = np.min(np.abs(student_points[:, None] - student_points[None, :]) + eye_mask)
    min_dist_diff = np.abs(min_dist_teacher - min_dist_student)
    correlation = np.corrcoef(teacher_points.real, student_points.real)[0,1]
    
    print(f"Symbol Error Rate: {ser:.4f} ({errors}/{len(teacher_points)} symbols)")
    print(f"Average MSE: {mse:.6f}")
    print(f"Average Power - Teacher: {power_teacher:.6f}, Student: {power_student:.6f}")
    print(f"Min Distance Diff: {min_dist_diff:.4f}, Real Correlation: {correlation:.4f}")
    
    print("="*60 + "\n")
    return {
        'ser': float(ser),
        'mse': float(mse),
        'power_teacher': float(power_teacher),
        'power_student': float(power_student),
        'power_diff': float(power_diff),
        'min_dist_teacher': float(min_dist_teacher),
        'min_dist_student': float(min_dist_student),
        'min_dist_diff': float(min_dist_diff),
        'correlation': float(correlation)
    }

# -----------------------------
# Main function
# -----------------------------
def main():
    # Load config
    config_file = f'{CONFIG_PATH}64qam.yaml'
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    # Load teacher
    teacher = MIMO_Fixed(config=config, training=False)
    ckpt = tf.train.Checkpoint(model=teacher)
    latest_ckpt = tf.train.latest_checkpoint(os.path.dirname(config['model_dir']))
    if latest_ckpt:
        ckpt.restore(latest_ckpt).expect_partial()
        print("✅ Teacher loaded successfully")
    else:
        raise FileNotFoundError(f"No teacher checkpoint found at {config['model_dir']}")
    
    num_bits_per_symbol = config['num_bits_per_symbol']
    print(f"Bits per symbol: {num_bits_per_symbol}")
    
    # Train student
    student = train_student(teacher, num_bits_per_symbol, epochs=200, batch_size=32, patience=300)
    
    # Evaluate
    metrics = evaluate_student(student, teacher, num_bits_per_symbol)
    
    # Wrap student as constellation layer
    student_layer = StudentConstellationLayer(student, num_bits_per_symbol)
    
    # Replace teacher in MIMO model
    model_test = MIMO_Fixed(config=config, training=False)
    model_test.constellation_layer = student_layer
    model_test.constellation.points = student_layer.points
    model_test.mapper.constellation.points = student_layer.points
    model_test.demapper.constellation.points = student_layer.points
    
    # BER simulation
    mc_fun = create_mc_function(model_test)
    ebno_dbs = np.arange(config['lower_bound'], config['upper_bound'], 0.25)
    ber, bler = sim_ber(mc_fun, ebno_dbs=ebno_dbs, batch_size=32, num_target_block_errors=1000, max_mc_iter=1000, verbose=True)
    
    # Save results
    results = {
        'MODULATION': 'MLP_student_enhanced',
        'CONFIG': config,
        'METRICS': metrics,
        'EBNO_DBS': ebno_dbs.tolist(),
        'BER': ber.numpy().tolist(),
        'BLER': bler.numpy().tolist()
    }
    output_file = f'{RESULTS_DIR}mlp_student_enhanced_results.yaml'
    with open(output_file, 'w') as f:
        yaml.dump(results, f)
    print(f"💾 Results saved to {output_file}")

if __name__ == "__main__":
    main()
