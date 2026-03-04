"""
Configuration file for Speech Emotion Recognition
"""

import os

# Paths
DATA_PATH = 'data/raw'
PROCESSED_DATA_PATH = 'data/processed'
MODEL_PATH = 'models'
LOGS_PATH = 'logs'

# Create directories if they don't exist
os.makedirs(DATA_PATH, exist_ok=True)
os.makedirs(PROCESSED_DATA_PATH, exist_ok=True)
os.makedirs(MODEL_PATH, exist_ok=True)
os.makedirs(LOGS_PATH, exist_ok=True)

# Audio parameters
SAMPLE_RATE = 22050
DURATION = 3  # seconds
N_MFCC = 40
N_MELS = 128
HOP_LENGTH = 512

# Emotion labels (modify based on your dataset)
EMOTIONS = {
    'angry': 0,
    'disgust': 1,
    'fear': 2,
    'happy': 3,
    'neutral': 4,
    'sad': 5,
    'surprise': 6
}

EMOTION_LABELS = list(EMOTIONS.keys())

# Model parameters
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2
TEST_SPLIT = 0.1

# Random seed for reproducibility
RANDOM_SEED = 42

