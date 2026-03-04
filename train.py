"""
Model training module for Speech Emotion Recognition
Builds and trains a deep learning model for emotion classification
"""

import os
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
import config
from preprocessing import load_processed_data


def build_model(input_shape, num_classes=len(config.EMOTIONS)):
    """
    Build a deep neural network for emotion classification
    
    Args:
        input_shape: Shape of input features
        num_classes: Number of emotion classes
    
    Returns:
        Compiled Keras model
    """
    model = models.Sequential([
        # Input layer
        layers.Input(shape=(input_shape,)),
        
        # Dense layers with dropout for regularization
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        # Output layer
        layers.Dense(num_classes, activation='softmax')
    ])
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def plot_training_history(history, save_path=config.LOGS_PATH):
    """
    Plot training and validation accuracy/loss
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Accuracy plot
    ax1.plot(history.history['accuracy'], label='Training Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Loss plot
    ax2.plot(history.history['loss'], label='Training Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'training_history.png'), dpi=300, bbox_inches='tight')
    print(f"Training history plot saved to {save_path}/training_history.png")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, save_path=config.LOGS_PATH):
    """
    Plot confusion matrix
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=config.EMOTION_LABELS,
                yticklabels=config.EMOTION_LABELS)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
    print(f"Confusion matrix saved to {save_path}/confusion_matrix.png")
    plt.close()


def train_model():
    """
    Main training function
    """
    print("Loading processed data...")
    X, y, filenames = load_processed_data() 
    
    print(f"\nDataset shape: {X.shape}")
    print(f"Number of samples: {len(X)}")
    print(f"Number of features: {X.shape[1]}")
    print(f"Number of classes: {len(config.EMOTIONS)}")
    
    # Split data into train, validation, and test sets
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=config.TEST_SPLIT, random_state=config.RANDOM_SEED, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=config.VALIDATION_SPLIT, random_state=config.RANDOM_SEED, stratify=y_temp
    )
    
    print(f"\nTraining samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")
    
    # Standardize features
    print("\nStandardizing features...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    # Save scaler
    with open(os.path.join(config.MODEL_PATH, 'scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)
    print(f"Scaler saved to {config.MODEL_PATH}/scaler.pkl")
    
    # Build model
    print("\nBuilding model...")
    model = build_model(X_train.shape[1])
    print(model.summary())
    
    # Callbacks
    checkpoint = callbacks.ModelCheckpoint(
        os.path.join(config.MODEL_PATH, 'best_model.h5'),
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    early_stopping = callbacks.EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    )
    
    # Train model
    print("\nTraining model...")
    history = model.fit(
        X_train, y_train,
        batch_size=config.BATCH_SIZE,
        epochs=config.EPOCHS,
        validation_data=(X_val, y_val),
        callbacks=[checkpoint, early_stopping, reduce_lr],
        verbose=1
    )
    
    # Plot training history
    plot_training_history(history)
    
    # Evaluate on test set
    print("\n" + "="*50)
    print("Evaluating on test set...")
    print("="*50)
    
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    
    # Predictions
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=config.EMOTION_LABELS))
    
    # Confusion matrix
    plot_confusion_matrix(y_test, y_pred)
    
    # Save final model
    model.save(os.path.join(config.MODEL_PATH, 'emotion_model.h5'))
    print(f"\nFinal model saved to {config.MODEL_PATH}/emotion_model.h5")
    
    # Save training history
    with open(os.path.join(config.LOGS_PATH, 'training_history.pkl'), 'wb') as f:
        pickle.dump(history.history, f)
    
    # Save model info
    model_info = {
        'input_shape': X_train.shape[1],
        'num_classes': len(config.EMOTIONS),
        'test_accuracy': float(test_accuracy),
        'test_loss': float(test_loss),
        'emotion_labels': config.EMOTION_LABELS
    }
    
    with open(os.path.join(config.MODEL_PATH, 'model_info.pkl'), 'wb') as f:
        pickle.dump(model_info, f)
    
    print("\n" + "="*50)
    print("Training completed successfully!")
    print("="*50)
    
    return model, scaler, history


if __name__ == "__main__":
    # Set random seeds for reproducibility
    np.random.seed(config.RANDOM_SEED)
    tf.random.set_seed(config.RANDOM_SEED)
    
    # Train model
    model, scaler, history = train_model()

