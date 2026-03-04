"""
Improved Model Training with Advanced Techniques
- Data Augmentation
- Better Architecture (LSTM + CNN)
- Class Weighting
- Advanced Callbacks
- Ensemble Methods
"""

import os
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
import config
from preprocessing import load_processed_data
import librosa


def augment_features(X, y, augmentation_factor=2):
    """
    Augment dataset by adding noise and slight variations
    
    Args:
        X: Feature array
        y: Labels
        augmentation_factor: How many augmented versions per sample
    
    Returns:
        Augmented X and y
    """
    print(f"\n🔄 Augmenting dataset (factor: {augmentation_factor})...")
    
    X_augmented = [X]
    y_augmented = [y]
    
    for i in range(augmentation_factor):
        # Add small random noise
        noise_factor = 0.002 * (i + 1)
        X_noisy = X + noise_factor * np.random.randn(*X.shape)
        X_augmented.append(X_noisy)
        y_augmented.append(y)
    
    X_final = np.vstack(X_augmented)
    y_final = np.concatenate(y_augmented)
    
    print(f"✅ Dataset augmented: {X.shape[0]} → {X_final.shape[0]} samples")
    
    return X_final, y_final


def build_lstm_model(input_shape, num_classes=len(config.EMOTIONS)):
    """
    Build LSTM-based model for sequential pattern learning
    
    Args:
        input_shape: Shape of input features
        num_classes: Number of emotion classes
    
    Returns:
        Compiled Keras model
    """
    model = models.Sequential([
        # Reshape for LSTM
        layers.Input(shape=(input_shape,)),
        layers.Reshape((input_shape, 1)),
        
        # LSTM layers
        layers.LSTM(256, return_sequences=True),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.LSTM(128, return_sequences=True),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.LSTM(64),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        # Dense layers
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        # Output layer
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def build_cnn_model(input_shape, num_classes=len(config.EMOTIONS)):
    """
    Build CNN-based model for spatial pattern learning
    
    Args:
        input_shape: Shape of input features
        num_classes: Number of emotion classes
    
    Returns:
        Compiled Keras model
    """
    model = models.Sequential([
        # Reshape for Conv1D
        layers.Input(shape=(input_shape,)),
        layers.Reshape((input_shape, 1)),
        
        # Conv1D layers
        layers.Conv1D(128, 5, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Dropout(0.3),
        
        layers.Conv1D(256, 5, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Dropout(0.3),
        
        layers.Conv1D(256, 3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Dropout(0.3),
        
        # Flatten and dense layers
        layers.Flatten(),
        
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        # Output layer
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def build_hybrid_model(input_shape, num_classes=len(config.EMOTIONS)):
    """
    Build hybrid CNN+LSTM model (best of both worlds)
    
    Args:
        input_shape: Shape of input features
        num_classes: Number of emotion classes
    
    Returns:
        Compiled Keras model
    """
    model = models.Sequential([
        # Input
        layers.Input(shape=(input_shape,)),
        layers.Reshape((input_shape, 1)),
        
        # CNN for feature extraction
        layers.Conv1D(128, 5, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Dropout(0.3),
        
        layers.Conv1D(256, 5, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Dropout(0.3),
        
        # LSTM for temporal patterns
        layers.LSTM(128, return_sequences=True),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.LSTM(64),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        # Dense layers
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        # Output
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def plot_training_history(history, model_name, save_path=config.LOGS_PATH):
    """Plot training history"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    ax1.plot(history.history['accuracy'], label='Training Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title(f'{model_name} - Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(history.history['loss'], label='Training Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title(f'{model_name} - Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f'training_history_{model_name.lower()}.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(y_true, y_pred, model_name, save_path=config.LOGS_PATH):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=config.EMOTION_LABELS,
                yticklabels=config.EMOTION_LABELS)
    plt.title(f'{model_name} - Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f'confusion_matrix_{model_name.lower()}.png'), dpi=300, bbox_inches='tight')
    plt.close()


def train_improved_model(model_type='hybrid', use_augmentation=True, augmentation_factor=2):
    """
    Train improved model with advanced techniques
    
    Args:
        model_type: 'hybrid', 'lstm', 'cnn', or 'dense'
        use_augmentation: Whether to use data augmentation
        augmentation_factor: Augmentation multiplier
    
    Returns:
        Trained model, scaler, history
    """
    print(f"\n{'='*70}")
    print(f"  IMPROVED MODEL TRAINING - {model_type.upper()}")
    print(f"{'='*70}\n")
    
    # Load data
    print("Loading processed data...")
    X, y, filenames = load_processed_data()
    
    print(f"\nOriginal dataset: {X.shape}")
    print(f"Features: {X.shape[1]}")
    print(f"Samples: {len(X)}")
    
    # Data augmentation
    if use_augmentation:
        X, y = augment_features(X, y, augmentation_factor)
    
    # Split data
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=config.TEST_SPLIT, random_state=config.RANDOM_SEED, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=config.VALIDATION_SPLIT, random_state=config.RANDOM_SEED, stratify=y_temp
    )
    
    print(f"\nFinal split:")
    print(f"  Training: {len(X_train)}")
    print(f"  Validation: {len(X_val)}")
    print(f"  Test: {len(X_test)}")
    
    # Standardize
    print("\nStandardizing features...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    # Compute class weights for imbalanced data
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    class_weight_dict = {i: weight for i, weight in enumerate(class_weights)}
    
    print("\nClass weights (for imbalanced data):")
    for emotion, idx in config.EMOTIONS.items():
        if idx in class_weight_dict:
            print(f"  {emotion}: {class_weight_dict[idx]:.3f}")
    
    # Save scaler
    with open(os.path.join(config.MODEL_PATH, f'scaler_{model_type}.pkl'), 'wb') as f:
        pickle.dump(scaler, f)
    
    # Build model
    print(f"\nBuilding {model_type.upper()} model...")
    
    if model_type == 'hybrid':
        model = build_hybrid_model(X_train.shape[1])
    elif model_type == 'lstm':
        model = build_lstm_model(X_train.shape[1])
    elif model_type == 'cnn':
        model = build_cnn_model(X_train.shape[1])
    else:  # dense
        from train import build_model
        model = build_model(X_train.shape[1])
    
    print(model.summary())
    
    # Callbacks
    checkpoint = callbacks.ModelCheckpoint(
        os.path.join(config.MODEL_PATH, f'best_model_{model_type}.h5'),
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    early_stopping = callbacks.EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=7,
        min_lr=1e-7,
        verbose=1
    )
    
    # Train
    print("\nTraining model...")
    history = model.fit(
        X_train, y_train,
        batch_size=config.BATCH_SIZE,
        epochs=config.EPOCHS * 2,  # More epochs for better convergence
        validation_data=(X_val, y_val),
        class_weight=class_weight_dict,
        callbacks=[checkpoint, early_stopping, reduce_lr],
        verbose=1
    )
    
    # Plot history
    plot_training_history(history, model_type)
    
    # Evaluate
    print("\n" + "="*70)
    print("EVALUATION ON TEST SET")
    print("="*70)
    
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    
    # Predictions
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=config.EMOTION_LABELS))
    
    # Confusion matrix
    plot_confusion_matrix(y_test, y_pred, model_type)
    
    # Save model
    model.save(os.path.join(config.MODEL_PATH, f'emotion_model_{model_type}.h5'))
    print(f"\nModel saved to models/emotion_model_{model_type}.h5")
    
    # Save info
    model_info = {
        'model_type': model_type,
        'input_shape': X_train.shape[1],
        'num_classes': len(config.EMOTIONS),
        'test_accuracy': float(test_accuracy),
        'test_loss': float(test_loss),
        'emotion_labels': config.EMOTION_LABELS,
        'augmentation_used': use_augmentation,
        'augmentation_factor': augmentation_factor if use_augmentation else 0
    }
    
    with open(os.path.join(config.MODEL_PATH, f'model_info_{model_type}.pkl'), 'wb') as f:
        pickle.dump(model_info, f)
    
    print("\n" + "="*70)
    print(f"{model_type.upper()} MODEL TRAINING COMPLETED!")
    print(f"Test Accuracy: {test_accuracy*100:.2f}%")
    print("="*70)
    
    return model, scaler, history


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train improved emotion recognition model')
    parser.add_argument(
        '--model',
        type=str,
        default='hybrid',
        choices=['hybrid', 'lstm', 'cnn', 'dense'],
        help='Model architecture to use'
    )
    parser.add_argument(
        '--augment',
        action='store_true',
        default=True,
        help='Use data augmentation'
    )
    parser.add_argument(
        '--aug-factor',
        type=int,
        default=2,
        help='Augmentation factor (multiplier)'
    )
    
    args = parser.parse_args()
    
    # Set seeds
    np.random.seed(config.RANDOM_SEED)
    tf.random.set_seed(config.RANDOM_SEED)
    
    # Train model
    model, scaler, history = train_improved_model(
        model_type=args.model,
        use_augmentation=args.augment,
        augmentation_factor=args.aug_factor
    )

