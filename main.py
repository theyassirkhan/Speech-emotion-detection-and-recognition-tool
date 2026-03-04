"""
Main entry point for Speech Emotion Recognition System
Provides a simple command-line interface to run different components
"""

import os
import sys
import argparse


def print_banner():
    """Print welcome banner"""
    banner = """
    ╔══════════════════════════════════════════════════════════╗
    ║                                                          ║
    ║      🎙️  SPEECH EMOTION RECOGNITION SYSTEM 🎙️          ║
    ║                                                          ║
    ║  Detect emotions from speech using Deep Learning        ║
    ║                                                          ║
    ╚══════════════════════════════════════════════════════════╝
    """
    print(banner)


def main():
    """Main function with CLI interface"""
    print_banner()
    
    parser = argparse.ArgumentParser(
        description='Speech Emotion Recognition System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Preprocess dataset
  python main.py --mode preprocess --data_path data/raw --dataset_type ravdess
  
  # Train model
  python main.py --mode train
  
  # Predict emotion from audio file
  python main.py --mode predict --audio_path test.wav
  
  # Launch web app
  python main.py --mode app
        """
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        choices=['preprocess', 'train', 'predict', 'app'],
        required=True,
        help='Operation mode: preprocess, train, predict, or app'
    )
    
    parser.add_argument(
        '--data_path',
        type=str,
        default='data/raw',
        help='Path to raw audio data (for preprocessing)'
    )
    
    parser.add_argument(
        '--dataset_type',
        type=str,
        default='ravdess',
        choices=['ravdess', 'tess', 'savee', 'auto'],
        help='Dataset type for label extraction'
    )
    
    parser.add_argument(
        '--audio_path',
        type=str,
        help='Path to audio file (for prediction)'
    )
    
    parser.add_argument(
        '--multimodal',
        action='store_true',
        help='Use multimodal analysis (audio + text) for better accuracy'
    )
    
    parser.add_argument(
        '--transformers',
        action='store_true',
        help='Use advanced AI transformers for text analysis (slower but more accurate)'
    )
    
    args = parser.parse_args()
    
    # Execute based on mode
    if args.mode == 'preprocess':
        print("\n📊 Starting data preprocessing...\n")
        from preprocessing import process_dataset, save_processed_data
        
        X, y, filenames = process_dataset(args.data_path, args.dataset_type)
        
        if len(X) > 0:
            save_processed_data(X, y, filenames)
            print("\n✅ Preprocessing completed successfully!")
        else:
            print("\n❌ No audio files were processed. Please check your data path.")
            sys.exit(1)
    
    elif args.mode == 'train':
        print("\n🎯 Starting model training...\n")
        
        # Check if processed data exists
        if not os.path.exists('data/processed/processed_data.pkl'):
            print("❌ Processed data not found!")
            print("Please run preprocessing first:")
            print("  python main.py --mode preprocess --data_path data/raw --dataset_type ravdess")
            sys.exit(1)
        
        from train import train_model
        
        model, scaler, history = train_model()
        print("\n✅ Training completed successfully!")
        print(f"Model saved to models/best_model.h5")
    
    elif args.mode == 'predict':
        if not args.audio_path:
            print("❌ Please provide --audio_path for prediction mode")
            sys.exit(1)
        
        if not os.path.exists(args.audio_path):
            print(f"❌ Audio file not found: {args.audio_path}")
            sys.exit(1)
        
        # Check if model exists
        if not os.path.exists('models/best_model.h5'):
            print("❌ Trained model not found!")
            print("Please train the model first:")
            print("  python main.py --mode train")
            sys.exit(1)
        
        print(f"\n🔍 Predicting emotion from: {args.audio_path}\n")
        
        # Choose prediction method
        if args.multimodal:
            print("🧠 Using multimodal analysis (audio + text)...")
            try:
                from multimodal_prediction import MultimodalEmotionPredictor
                predictor = MultimodalEmotionPredictor(use_transformers=args.transformers)
                result = predictor.predict(args.audio_path, audio_weight=0.7, text_weight=0.3)
            except ImportError as e:
                print(f"⚠️  Multimodal not available: {e}")
                print("Falling back to audio-only analysis...")
                from predict import EmotionPredictor
                predictor = EmotionPredictor()
                result = predictor.predict(args.audio_path)
        else:
            print("🎵 Using audio-only analysis...")
            from predict import EmotionPredictor
            predictor = EmotionPredictor()
            result = predictor.predict(args.audio_path)
        
        # Display results
        print("\n" + "="*60)
        print("EMOTION PREDICTION RESULT")
        print("="*60)
        
        if 'error' in result:
            print(f"❌ Error: {result['error']}")
        else:
            print(f"\n📁 File: {args.audio_path}")
            
            # Show transcribed text if available
            if result.get('text'):
                print(f"\n🎙️  Transcribed Speech: \"{result['text']}\"")
            
            print(f"\n🎭 Predicted Emotion: {result['emotion'].upper()}")
            print(f"📊 Confidence: {result['confidence']*100:.2f}%")
            
            # Show analysis mode
            if result.get('mode'):
                print(f"🔬 Analysis Mode: {result['mode'].upper()}")
            
            # Show breakdown for multimodal analysis
            if result.get('mode') == 'multimodal' and 'audio_prediction' in result:
                print(f"\n🔍 Detailed Breakdown:")
                print(f"  🎵 Audio Analysis: {result['audio_prediction']['emotion'].upper()} ({result['audio_prediction']['confidence']*100:.1f}%)")
                print(f"  📄 Text Analysis: {result['text_prediction']['emotion'].upper()} ({result['text_prediction']['confidence']*100:.1f}%)")
                if result.get('agreement') is not None:
                    agreement_text = "✅ AGREE" if result['agreement'] else "❌ DIFFER"
                    print(f"  🤝 Agreement: {agreement_text}")
            
            print("\n🏆 Top 3 Predictions:")
            for i, (emotion, prob) in enumerate(result['top_3'], 1):
                print(f"  {i}. {emotion.capitalize():12s} {prob*100:.2f}%")
            
            print("\n📈 All Probabilities:")
            for emotion, prob in sorted(result['probabilities'].items(), key=lambda x: x[1], reverse=True):
                bar = '█' * int(prob * 50)
                print(f"  {emotion.capitalize():12s} {bar} {prob*100:.2f}%")
        
        print("\n" + "="*60)
    
    elif args.mode == 'app':
        print("\n🌐 Launching Streamlit web application...\n")
        
        # Check if model exists
        if not os.path.exists('models/best_model.h5'):
            print("⚠️  Warning: Trained model not found!")
            print("The app will launch but won't work until you train the model.")
            print("\nTo train the model, run:")
            print("  python main.py --mode train")
            print("\nLaunching app anyway...\n")
        
        import subprocess
        subprocess.run([sys.executable, '-m', 'streamlit', 'run', 'app.py'])


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Operation cancelled by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ An error occurred: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

