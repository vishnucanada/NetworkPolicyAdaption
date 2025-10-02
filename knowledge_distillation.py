import os
import tensorflow as tf
import numpy as np
import yaml
from dotenv import load_dotenv
from sionna.phy.utils import sim_ber
from network_policy_adaption import MIMO_Fixed, create_mc_function

# ----------------------------------------------------------------------
# Load environment variables
# ----------------------------------------------------------------------
load_dotenv()
CONFIG_PATH = os.environ.get('CONFIG_DIR')
RESULTS_DIR = os.environ.get('RESULTS_DIR')

# ----------------------------------------------------------------------
# Enhanced MLP Student definition
# ----------------------------------------------------------------------
class MLPStudent(tf.keras.Model):
    """Enhanced student MLP with residual connections and layer normalization."""
    def __init__(self, num_bits_per_symbol, hidden_units=[512, 256, 128], dropout_rate=0.15):
        super().__init__()
        self.num_bits = num_bits_per_symbol
        self.hidden_units = hidden_units
        
        # Input projection for residual connections
        self.input_proj = tf.keras.layers.Dense(hidden_units[0], activation=None)
        self.input_norm = tf.keras.layers.LayerNormalization()
        
        # Build hidden layers with residual connections
        self.blocks = []
        for i, units in enumerate(hidden_units):
            block = {
                'dense': tf.keras.layers.Dense(units, activation=None),
                'norm': tf.keras.layers.LayerNormalization(),
                'activation': tf.keras.layers.Activation('gelu'),
                'dropout': tf.keras.layers.Dropout(dropout_rate) if dropout_rate > 0 else None,
                'use_residual': (i > 0 and units == hidden_units[i-1])
            }
            self.blocks.append(block)
        
        # Output projection
        self.out_dense = tf.keras.layers.Dense(128, activation='gelu')
        self.out_norm = tf.keras.layers.LayerNormalization()
        self.out_layer = tf.keras.layers.Dense(2, activation=None)  # Re/Im

    def call(self, x, training=False):
        x = tf.cast(x, tf.float32)
        x = 2.0 * x - 1.0  # Normalize bits from {0,1} → [-1,1]
        
        # Initial projection
        x = self.input_proj(x)
        x = self.input_norm(x)
        
        # Process through blocks with residual connections
        for block in self.blocks:
            residual = x if block['use_residual'] else None
            
            x = block['dense'](x)
            x = block['norm'](x)
            x = block['activation'](x)
            
            if block['dropout'] is not None:
                x = block['dropout'](x, training=training)
            
            # Add residual connection if applicable
            if residual is not None:
                x = x + residual
        
        # Output projection
        x = self.out_dense(x)
        x = self.out_norm(x)
        return self.out_layer(x)

def generate_all_bits(num_bits):
    """Generate all possible bit sequences of length num_bits."""
    num_samples = 2**num_bits
    bits = np.array([list(np.binary_repr(i, width=num_bits)) 
                     for i in range(num_samples)], dtype=np.float32)
    return bits

# ----------------------------------------------------------------------
# Wrap student as constellation layer for MIMO_Fixed
# ----------------------------------------------------------------------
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

# ----------------------------------------------------------------------
# Enhanced loss functions
# ----------------------------------------------------------------------
def enhanced_loss(y_true, y_pred, alpha=0.5, beta=0.1):
    """
    Multi-objective loss:
    1. MSE between predicted and true constellation points
    2. Power normalization constraint
    3. Minimum distance preservation
    """
    # Convert to complex
    y_true_c = tf.complex(y_true[:, 0], y_true[:, 1])
    y_pred_c = tf.complex(y_pred[:, 0], y_pred[:, 1])
    
    # 1. Complex MSE (main objective)
    mse = tf.reduce_mean(tf.abs(y_true_c - y_pred_c)**2)
    
    # 2. Power normalization constraint
    avg_power_true = tf.reduce_mean(tf.abs(y_true_c)**2)
    avg_power_pred = tf.reduce_mean(tf.abs(y_pred_c)**2)
    power_loss = tf.square(avg_power_pred - avg_power_true)
    
    # 3. Minimum distance preservation
    min_dist_loss = 0.0
    batch_size = tf.shape(y_pred_c)[0]
    if batch_size > 1:
        # Pairwise distances
        dists_true = tf.abs(y_true_c[:, None] - y_true_c[None, :])
        dists_pred = tf.abs(y_pred_c[:, None] - y_pred_c[None, :])
        
        # Focus on non-diagonal elements
        mask = 1.0 - tf.eye(batch_size)
        dists_true_masked = dists_true * mask
        dists_pred_masked = dists_pred * mask
        
        # Preserve relative distances
        min_dist_loss = tf.reduce_mean(tf.square(dists_true_masked - dists_pred_masked))
    
    total_loss = mse + alpha * power_loss + beta * min_dist_loss
    return total_loss, mse, power_loss, min_dist_loss

# ----------------------------------------------------------------------
# Training student to learn teacher constellation
# ----------------------------------------------------------------------
def train_student(teacher_model, num_bits_per_symbol, 
                  epochs=1000, batch_size=64, patience=150, 
                  hidden_units=[512, 256, 128], dropout_rate=0.15):
    """
    Train student with enhanced training strategy:
    - Cosine annealing with warm restarts
    - Early stopping
    - Gradient clipping
    - Optional data augmentation
    """
    # Get teacher constellation
    teacher_constellation = teacher_model.constellation_layer.points.numpy()
    teacher_targets = np.stack([np.real(teacher_constellation), 
                                np.imag(teacher_constellation)], axis=1)

    # Prepare dataset
    bit_inputs = generate_all_bits(num_bits_per_symbol)
    dataset = tf.data.Dataset.from_tensor_slices((bit_inputs, teacher_targets))
    dataset = dataset.shuffle(2**num_bits_per_symbol).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    # Initialize student
    student = MLPStudent(num_bits_per_symbol, hidden_units=hidden_units, dropout_rate=dropout_rate)

    # Learning rate schedule: Cosine annealing with warm restarts
    lr_schedule = tf.keras.optimizers.schedules.CosineDecayRestarts(
        initial_learning_rate=1e-3,
        first_decay_steps=100,
        t_mul=2.0,
        m_mul=0.9,
        alpha=1e-4
    )
    
    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=lr_schedule,
        weight_decay=1e-5
    )

    # Training loop with early stopping
    best_loss = float('inf')
    patience_counter = 0
    best_weights = None
    
    print(f"Training student MLP for up to {epochs} epochs...")
    print(f"Architecture: {hidden_units}, Dropout: {dropout_rate}")
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        epoch_mse = 0.0
        epoch_power = 0.0
        epoch_dist = 0.0
        num_batches = 0
        
        for batch_bits, batch_targets in dataset:
            with tf.GradientTape() as tape:
                pred = student(batch_bits, training=True)
                loss, mse, power_loss, dist_loss = enhanced_loss(batch_targets, pred)
            
            # Compute gradients with clipping
            grads = tape.gradient(loss, student.trainable_variables)
            grads, global_norm = tf.clip_by_global_norm(grads, 1.0)
            optimizer.apply_gradients(zip(grads, student.trainable_variables))
            
            epoch_loss += loss.numpy()
            epoch_mse += mse.numpy()
            epoch_power += power_loss.numpy()
            epoch_dist += dist_loss.numpy()
            num_batches += 1
        
        # Average losses
        epoch_loss /= num_batches
        epoch_mse /= num_batches
        epoch_power /= num_batches
        epoch_dist /= num_batches
        
        # Early stopping check
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            patience_counter = 0
            best_weights = student.get_weights()
        else:
            patience_counter += 1
        
        # Logging
        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"Epoch {epoch + 1}/{epochs} - Loss: {epoch_loss:.6f} "
                  f"(MSE: {epoch_mse:.6f}, Power: {epoch_power:.6f}, Dist: {epoch_dist:.6f}) "
                  f"- Patience: {patience_counter}/{patience}")
        
        # Early stopping
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch + 1}")
            break
    
    # Restore best weights
    if best_weights is not None:
        student.set_weights(best_weights)
        print(f"✅ Restored best weights (loss: {best_loss:.6f})")
    
    return student

# ----------------------------------------------------------------------
# Evaluation metrics
# ----------------------------------------------------------------------
def evaluate_student(student, teacher_model, num_bits_per_symbol):
    """Comprehensive evaluation of student vs teacher."""
    print("\n" + "="*60)
    print("EVALUATION METRICS")
    print("="*60)
    
    all_bits = generate_all_bits(num_bits_per_symbol)
    
    # Get teacher points
    teacher_points = teacher_model.constellation_layer.points.numpy()
    
    # Get student predictions
    student_pred = student(all_bits, training=False)
    student_points = tf.complex(student_pred[:, 0], student_pred[:, 1]).numpy()
    
    # 1. Symbol error rate (points that differ significantly)
    errors = np.sum(np.abs(teacher_points - student_points) > 0.01)
    ser = errors / len(teacher_points)
    print(f"Symbol Error Rate: {ser:.4f} ({errors}/{len(teacher_points)} symbols)")
    
    # 2. Average MSE
    mse = np.mean(np.abs(teacher_points - student_points)**2)
    print(f"Average MSE: {mse:.6f}")
    
    # 3. Power comparison
    power_teacher = np.mean(np.abs(teacher_points)**2)
    power_student = np.mean(np.abs(student_points)**2)
    power_diff = np.abs(power_teacher - power_student)
    print(f"Average Power - Teacher: {power_teacher:.6f}, Student: {power_student:.6f}")
    print(f"Power Difference: {power_diff:.6f} ({100*power_diff/power_teacher:.2f}%)")
    
    # 4. Minimum distance preservation
    eye_mask = 1e10 * np.eye(len(teacher_points))
    min_dist_teacher = np.min(np.abs(teacher_points[:, None] - teacher_points[None, :]) + eye_mask)
    min_dist_student = np.min(np.abs(student_points[:, None] - student_points[None, :]) + eye_mask)
    min_dist_diff = np.abs(min_dist_teacher - min_dist_student)
    print(f"Minimum Distance - Teacher: {min_dist_teacher:.4f}, Student: {min_dist_student:.4f}")
    print(f"Min Distance Difference: {min_dist_diff:.4f} ({100*min_dist_diff/min_dist_teacher:.2f}%)")
    
    # 5. Correlation between teacher and student points
    correlation = np.corrcoef(teacher_points.real, student_points.real)[0, 1]
    print(f"Real Part Correlation: {correlation:.4f}")
    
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

# ----------------------------------------------------------------------
# Ensemble training (optional)
# ----------------------------------------------------------------------
def train_ensemble(teacher_model, num_bits_per_symbol, n_models=3, **train_kwargs):
    """Train ensemble of students for improved robustness."""
    print(f"\n{'='*60}")
    print(f"TRAINING ENSEMBLE OF {n_models} STUDENTS")
    print(f"{'='*60}\n")
    
    students = []
    for i in range(n_models):
        print(f"\n--- Training Student {i+1}/{n_models} ---")
        student = train_student(teacher_model, num_bits_per_symbol, **train_kwargs)
        students.append(student)
        evaluate_student(student, teacher_model, num_bits_per_symbol)
    
    class EnsembleStudent(tf.keras.Model):
        def __init__(self, models):
            super().__init__()
            self.models = models
        
        def call(self, x, training=False):
            predictions = tf.stack([m(x, training=training) for m in self.models], axis=0)
            return tf.reduce_mean(predictions, axis=0)
    
    ensemble = EnsembleStudent(students)
    print(f"\n✅ Ensemble of {n_models} students created")
    return ensemble

# ----------------------------------------------------------------------
# Main function
# ----------------------------------------------------------------------
def main():
    print("="*60)
    print("MLP STUDENT TRAINING - KNOWLEDGE DISTILLATION")
    print("="*60)
    
    # Load teacher model and config
    config_file = f'{CONFIG_PATH}64qam.yaml'
    print(f"\nLoading config from: {config_file}")
    
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    teacher = MIMO_Fixed(config=config, training=False)
    ckpt = tf.train.Checkpoint(model=teacher)
    latest_ckpt = tf.train.latest_checkpoint(os.path.dirname(config['model_dir']))
    
    if latest_ckpt:
        ckpt.restore(latest_ckpt).expect_partial()
        print("✅ Teacher model loaded successfully")
    else:
        raise FileNotFoundError(f"Teacher checkpoint not found at {config['model_dir']}")

    num_bits_per_symbol = config['num_bits_per_symbol']
    print(f"Bits per symbol: {num_bits_per_symbol}")
    print(f"Constellation size: {2**num_bits_per_symbol}")

    # Training configuration
    TRAIN_CONFIG = {
        'epochs': 1000,
        'batch_size': 64,
        'patience': 150,
        'hidden_units': [512, 256, 128],
        'dropout_rate': 0.15
    }
    
    # Option 1: Train single student (default)
    USE_ENSEMBLE = False  # Set to True to train ensemble
    
    if USE_ENSEMBLE:
        student = train_ensemble(
            teacher_model=teacher,
            num_bits_per_symbol=num_bits_per_symbol,
            n_models=3,
            **TRAIN_CONFIG
        )
    else:
        print("\n🎓 Training single student MLP...")
        student = train_student(
            teacher_model=teacher,
            num_bits_per_symbol=num_bits_per_symbol,
            **TRAIN_CONFIG
        )
        
        # Evaluate student
        metrics = evaluate_student(student, teacher, num_bits_per_symbol)

    # Wrap student as constellation layer
    print("\n🔧 Wrapping student as constellation layer...")
    student_layer = StudentConstellationLayer(student, num_bits_per_symbol)

    # Initialize MIMO model and replace teacher constellation
    model_test = MIMO_Fixed(config=config, training=False)
    model_test.constellation_layer = student_layer
    model_test.constellation.points = student_layer.points
    model_test.mapper.constellation.points = student_layer.points
    model_test.demapper.constellation.points = student_layer.points
    print("✅ Student integrated into MIMO model")

    # Monte Carlo simulation
    print("\n📊 Running BER/BLER simulation...")
    mc_fun = create_mc_function(model_test)
    ebno_dbs = np.arange(config['lower_bound'], config['upper_bound'], 0.25)

    ber, bler = sim_ber(
        mc_fun,
        ebno_dbs=ebno_dbs,
        batch_size=256,
        num_target_block_errors=1000,
        max_mc_iter=1000,
        verbose=True
    )

    print("\n✅ Simulation complete")
    print(f"BER range: {ber.numpy().min():.6e} - {ber.numpy().max():.6e}")
    print(f"BLER range: {bler.numpy().min():.6e} - {bler.numpy().max():.6e}")

    # Save results
    results = {
        'MODULATION': 'MLP_student_enhanced',
        'CONFIG': config,
        'TRAIN_CONFIG': TRAIN_CONFIG,
        'METRICS': metrics if not USE_ENSEMBLE else None,
        'EBNO_DBS': ebno_dbs.tolist(),
        'BER': ber.numpy().tolist(),
        'BLER': bler.numpy().tolist()
    }
    
    output_file = f'{RESULTS_DIR}mlp_student_enhanced_results.yaml'
    with open(output_file, 'w') as f:
        yaml.dump(results, f)
    
    print(f"\n💾 Results saved to: {output_file}")
    print("="*60)

if __name__ == "__main__":
    main()