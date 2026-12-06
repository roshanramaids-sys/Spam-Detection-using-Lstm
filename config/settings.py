"""Centralized configuration and constants for SENTINEL AI."""

from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DATABASE_DIR = BASE_DIR / "database"
ASSETS_DIR = BASE_DIR / "assets"

# Model and artifact paths
MODEL_WEIGHTS_PATH = MODELS_DIR / "sentinel_lstm.pt"
TOKENIZER_PATH = MODELS_DIR / "tokenizer.json"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

# SQLite database paths
DB_PATH = DATABASE_DIR / "sentinel_history.db"
SCHEMA_PATH = DATABASE_DIR / "schema.sql"

# Dataset configuration
UCI_SMS_SPAM_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
DATASET_FILE_PATH = DATA_DIR / "SMSSpamCollection"
DATASET_SOURCE_NAME = "UCI SMS Spam Collection Dataset (v1)"

# LSTM & Tokenizer hyperparameters
MAX_VOCAB_SIZE = 10000
MAX_SEQ_LENGTH = 128
EMBEDDING_DIM = 64
HIDDEN_DIM = 64
NUM_LAYERS = 2
DROPOUT = 0.35
BIDIRECTIONAL = True

# Training hyperparameters
BATCH_SIZE = 64
EPOCHS = 12
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
TEST_SIZE = 0.20
VAL_SIZE = 0.15  # Fraction of train+val split used for validation
RANDOM_SEED = 42

# Smart confidence thresholds
DEFAULT_SPAM_THRESHOLD = 0.65
DEFAULT_HAM_THRESHOLD = 0.35

# Batch upload limits
MAX_UPLOAD_SIZE_MB = 10
MAX_BATCH_ROWS = 5000

# Application identity
APP_NAME = "SENTINEL AI"
APP_SUBTITLE = "Neural Message Intelligence & Spam Defense System"
APP_VERSION = "1.0.0"
