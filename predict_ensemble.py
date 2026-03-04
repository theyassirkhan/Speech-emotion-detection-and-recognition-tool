"""
Ensemble Prediction for Better Accuracy
Combines multiple models to make more accurate predictions
"""

import os
import numpy as np
import pickle
from tensorflow import keras
import config
from preprocessing import extract_features


class EnsemblePredictor:
    """
    Ensemble predictor that combines multiple models
    """
    
    def __init__(self, model_types=['hybrid', 'lstm', 'cnn', 'dense']):
        """
        Initialize ensemble predictor
        
        Args:
            model_types: List of model types to use in ensemble
        """
        print("Loading ensemble models...")
        
        self.models = []
        self.scalers = []
        self.model_types = []
        self.model_weights = []
        
        for model_type in model_types:
            model_path = os.path.join(config.MODEL_PATH, f'best_model_{model_type}.h5')
            scaler_path = os.path.join(config.MODEL_PATH, f'scaler_{model_type}.pkl')
            info_path = os.path.join(config.MODEL_PATH, f'model_info_{model_type}.pkl')
            
            if os.path.exists(model_path) and os.path.exists(scaler_path):
                try:
                    # Load model
                    model = keras.models.load_model(model_path)
                    
                    # Load scaler
                    with open(scaler_path, 'rb') as f:
                        scaler = pickle.load(f)
                    
                    # Load info to get accuracy (for weighting)
                    if os.path.exists(info_path):
                        with open(info_path, 'rb') as f:
                            info = pickle.load(f)
                        accuracy = info.get('test_accuracy', 0.5)
                    else:
                        accuracy = 0.5
                    
                    self.models.append(model)
                    self.scalers.append(scaler)
                    self.model_types.append(model_type)
                    self.model_weights.append(accuracy)
                    
                    print(f"  ✅ Loaded {model_type} model (accuracy: {accuracy*100:.2f}%)")
                
                except Exception as e:
                    print(f"  ⚠️  Could not load {model_type} model: {e}")
        
        if len(self.models) == 0:
            raise ValueError("No models could be loaded! Train models first.")
        
        # Normalize weights
        total_weight = sum(self.model_weights)
        self.model_weights = [w/total_weight for w in self.model_weights]
        
        print(f"\n✅ Ensemble ready with {len(self.models)} models")
        print(f"   Model weights: {dict(zip(self.model_types, [f'{w:.3f}' for w in self.model_weights]))}")
        
        self.emotion_labels = config.EMOTION_LABELS
    
    def predict(self, audio_path, method='weighted_average'):
        """
        Predict emotion using ensemble of models
        
        Args:
            audio_path: Path to audio file
            method: 'weighted_average', 'voting', or 'max_confidence'
        
        Returns:
            Dictionary with prediction results
        """
        try:
            # Extract features
            features = extract_features(audio_path)
            
            if features is None:
                return {'error': 'Failed to extract features from audio'}
            
            # Get predictions from all models
            all_predictions = []
            all_probabilities = []
            
            for model, scaler in zip(self.models, self.scalers):
                # Scale features
                features_scaled = scaler.transform(features.reshape(1, -1))
                
                # Predict
                probs = model.predict(features_scaled, verbose=0)[0]
                pred = np.argmax(probs)
                
                all_predictions.append(pred)
                all_probabilities.append(probs)
            
            # Combine predictions based on method
            if method == 'weighted_average':
                # Weighted average of probabilities
                weighted_probs = np.zeros(len(self.emotion_labels))
                for probs, weight in zip(all_probabilities, self.model_weights):
                    weighted_probs += probs * weight
                
                final_probs = weighted_probs
                predicted_idx = np.argmax(final_probs)
            
            elif method == 'voting':
                # Majority voting
                votes = np.bincount(all_predictions, minlength=len(self.emotion_labels))
                predicted_idx = np.argmax(votes)
                
                # Get average probabilities for display
                final_probs = np.mean(all_probabilities, axis=0)
            
            elif method == 'max_confidence':
                # Use prediction with highest confidence
                max_confidences = [np.max(probs) for probs in all_probabilities]
                best_model_idx = np.argmax(max_confidences)
                
                final_probs = all_probabilities[best_model_idx]
                predicted_idx = all_predictions[best_model_idx]
            
            else:
                # Default: weighted average
                weighted_probs = np.zeros(len(self.emotion_labels))
                for probs, weight in zip(all_probabilities, self.model_weights):
                    weighted_probs += probs * weight
                final_probs = weighted_probs
                predicted_idx = np.argmax(final_probs)
            
            # Get predicted emotion
            predicted_emotion = self.emotion_labels[predicted_idx]
            confidence = float(final_probs[predicted_idx])
            
            # Get all probabilities
            probabilities = {
                emotion: float(prob)
                for emotion, prob in zip(self.emotion_labels, final_probs)
            }
            
            # Sort by probability
            sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
            
            # Individual model predictions (for debugging)
            individual_predictions = {}
            for model_type, pred, probs in zip(self.model_types, all_predictions, all_probabilities):
                individual_predictions[model_type] = {
                    'emotion': self.emotion_labels[pred],
                    'confidence': float(probs[pred]),
                    'probabilities': {
                        emotion: float(prob)
                        for emotion, prob in zip(self.emotion_labels, probs)
                    }
                }
            
            result = {
                'emotion': predicted_emotion,
                'confidence': confidence,
                'probabilities': probabilities,
                'top_3': sorted_probs[:3],
                'method': method,
                'num_models': len(self.models),
                'individual_predictions': individual_predictions
            }
            
            return result
        
        except Exception as e:
            return {'error': f'Prediction failed: {str(e)}'}


def compare_predictions(audio_path):
    """
    Compare predictions from different methods
    
    Args:
        audio_path: Path to audio file
    
    Returns:
        Dictionary with all method results
    """
    predictor = EnsemblePredictor()
    
    methods = ['weighted_average', 'voting', 'max_confidence']
    results = {}
    
    for method in methods:
        result = predictor.predict(audio_path, method=method)
        results[method] = result
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Ensemble prediction for emotion recognition')
    parser.add_argument('audio_path', type=str, help='Path to audio file')
    parser.add_argument(
        '--method',
        type=str,
        default='weighted_average',
        choices=['weighted_average', 'voting', 'max_confidence', 'compare'],
        help='Ensemble method to use'
    )
    parser.add_argument(
        '--show-individual',
        action='store_true',
        help='Show individual model predictions'
    )
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("ENSEMBLE EMOTION PREDICTION")
    print("="*70)
    
    if args.method == 'compare':
        # Compare all methods
        results = compare_predictions(args.audio_path)
        
        print(f"\nFile: {args.audio_path}\n")
        
        for method, result in results.items():
            if 'error' not in result:
                print(f"{method.upper()}:")
                print(f"  Emotion: {result['emotion'].upper()}")
                print(f"  Confidence: {result['confidence']*100:.2f}%")
                print()
    
    else:
        # Single method
        predictor = EnsemblePredictor()
        result = predictor.predict(args.audio_path, method=args.method)
        
        print(f"\nFile: {args.audio_path}")
        print(f"Method: {args.method}\n")
        
        if 'error' in result:
            print(f"❌ Error: {result['error']}")
        else:
            print(f"🎭 Predicted Emotion: {result['emotion'].upper()}")
            print(f"📊 Confidence: {result['confidence']*100:.2f}%")
            print(f"🤖 Models Used: {result['num_models']}")
            
            print("\n🏆 Top 3 Predictions:")
            for i, (emotion, prob) in enumerate(result['top_3'], 1):
                bar = '█' * int(prob * 40)
                print(f"  {i}. {emotion.capitalize():12s} {bar} {prob*100:.2f}%")
            
            if args.show_individual:
                print("\n📊 Individual Model Predictions:")
                for model_type, pred_info in result['individual_predictions'].items():
                    print(f"\n  {model_type.upper()}:")
                    print(f"    Emotion: {pred_info['emotion'].capitalize()}")
                    print(f"    Confidence: {pred_info['confidence']*100:.2f}%")
    
    print("\n" + "="*70)

