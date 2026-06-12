# Hyperparameters in one place

# Model
SAMPLE_RATE = 16000
N_MELS = 80
N_CLASSES = 29
RNN_HIDDEN = 512
RNN_LAYERS = 4

# Audio preprocessing
N_FFT = 400          # 25ms window at 16kHz
HOP_LENGTH = 160     # 10ms stride at 16kHz

# Training
BATCH_SIZE = 32      # drop to 16 if CUDA out of memory (8GB VRAM)
LEARNING_RATE = 3e-4
NUM_EPOCHS = 100
GRADIENT_CLIP = 5.0
NUM_WORKERS = 4      # DataLoader workers for CPU-side preprocessing

# SpecAugment (training split only)
FREQ_MASK = 15       # max masked mel bins per mask
TIME_MASK = 35       # max masked time frames per mask

# Data
DATA_DIR = "./data"
TRAIN_URL = "train-clean-100"
DEV_URL = "dev-clean"
TEST_URL = "test-clean"

# Sanity check (overfit tiny subset)
SANITY_CHECK_SIZE = 100
SANITY_CHECK_STEPS = 1000
