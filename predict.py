"""
Prediction module for Speech Emotion Recognition
Loads trained model and makes predictions on new audio files
"""

import os
import numpy as np
import pickle
import librosa
from tensorflow import keras
import config
from preprocessing import extract_features


class EmotionPredictor:
    """
    Emotion prediction class
    """
    
    def __init__(self, model_path=None, scaler_path=None, use_improved=True):
        """
        Initialize predictor with model and scaler
        
        Args:
            model_path: Path to trained model
            scaler_path: Path to fitted scaler
            use_improved: Use improved hybrid model (91% accuracy) vs original (70%)
        """
        if model_path is None:
            if use_improved and os.path.exists(os.path.join(config.MODEL_PATH, 'best_model_hybrid.h5')):
                model_path = os.path.join(config.MODEL_PATH, 'best_model_hybrid.h5')
                print("✨ Using IMPROVED HYBRID model (91% accuracy)")
            else:
                model_path = os.path.join(config.MODEL_PATH, 'best_model.h5')
                print("📊 Using original model (70% accuracy)")
        if scaler_path is None:
            if use_improved and os.path.exists(os.path.join(config.MODEL_PATH, 'scaler_hybrid.pkl')):
                scaler_path = os.path.join(config.MODEL_PATH, 'scaler_hybrid.pkl')
            else:
                scaler_path = os.path.join(config.MODEL_PATH, 'scaler.pkl')
        
        print("Loading model and scaler...")
        
        # Load model
        try:
            self.model = keras.models.load_model(model_path)
            print(f"Model loaded from {model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
        
        # Load scaler
        try:
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
            print(f"Scaler loaded from {scaler_path}")
        except Exception as e:
            print(f"Error loading scaler: {e}")
            raise
        
        # Load model info if available
        try:
            info_path = os.path.join(config.MODEL_PATH, 'model_info.pkl')
            with open(info_path, 'rb') as f:
                self.model_info = pickle.load(f)
        except:
            self.model_info = None
        
        self.emotion_labels = config.EMOTION_LABELS
    
    def predict(self, audio_path):
        """
        Predict emotion from audio file
        
        Args:
            audio_path: Path to audio file
        
        Returns:
            Dictionary with predicted emotion and probabilities
        """
        try:
            # Extract features
            features = extract_features(audio_path)
            
            if features is None:
                return {'error': 'Failed to extract features from audio'}
            
            # Reshape and scale
            features = features.reshape(1, -1)
            features = self.scaler.transform(features)
            
            # Predict
            predictions = self.model.predict(features, verbose=0)[0]
            
            # Get predicted emotion
            predicted_idx = np.argmax(predictions)
            predicted_emotion = self.emotion_labels[predicted_idx]
            confidence = float(predictions[predicted_idx])
            
            # Cap confidence at 99.98% (never show 100%)
            if confidence >= 1.0:
                confidence = 0.9998
            
            # Get all probabilities
            probabilities = {
                emotion: float(prob) 
                for emotion, prob in zip(self.emotion_labels, predictions)
            }
            
            # Cap all probabilities at 99.98%
            for emotion in probabilities:
                if probabilities[emotion] >= 1.0:
                    probabilities[emotion] = 0.9998
            
            # Sort by probability
            sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
            
            result = {
                'emotion': predicted_emotion,
                'confidence': confidence,
                'probabilities': probabilities,
                'top_3': sorted_probs[:3]
            }
            
            return result
        
        except Exception as e:
            return {'error': f'Prediction failed: {str(e)}'}
    
    def predict_batch(self, audio_paths):
        """
        Predict emotions for multiple audio files
        
        Args:
            audio_paths: List of paths to audio files
        
        Returns:
            List of prediction results
        """
        results = []
        for audio_path in audio_paths:
            result = self.predict(audio_path)
            results.append({
                'file': os.path.basename(audio_path),
                'result': result
            })
        return results


def predict_from_file(audio_path):
    """
    Convenience function to predict emotion from a single audio file
    
    Args:
        audio_path: Path to audio file
    
    Returns:
        Prediction result
    """
    predictor = EmotionPredictor()
    return predictor.predict(audio_path)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Predict emotion from audio file')
    parser.add_argument('audio_path', type=str, help='Path to audio file')
    parser.add_argument('--model', type=str, default=None, help='Path to model file')
    parser.add_argument('--scaler', type=str, default=None, help='Path to scaler file')
    
    args = parser.parse_args()
    
    # Create predictor
    predictor = EmotionPredictor(model_path=args.model, scaler_path=args.scaler)
    
    # Predict
    result = predictor.predict(args.audio_path)
    
    # Display results
    print("\n" + "="*50)
    print("EMOTION PREDICTION RESULT")
    print("="*50)
    
    if 'error' in result:
        print(f"Error: {result['error']}")
    else:
        print(f"\nFile: {args.audio_path}")
        print(f"\nPredicted Emotion: {result['emotion'].upper()}")
        print(f"Confidence: {result['confidence']*100:.2f}%")
        
        print("\nTop 3 Predictions:")
        for i, (emotion, prob) in enumerate(result['top_3'], 1):
            print(f"  {i}. {emotion.capitalize()}: {prob*100:.2f}%")
        
        print("\nAll Probabilities:")
        for emotion, prob in sorted(result['probabilities'].items(), key=lambda x: x[1], reverse=True):
            bar = '█' * int(prob * 50)
            print(f"  {emotion.capitalize():12s} {bar} {prob*100:.2f}%")
    
    print("\n" + "="*50)

