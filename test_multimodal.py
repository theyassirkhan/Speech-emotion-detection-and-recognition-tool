"""
Test script for multimodal emotion prediction
"""

from multimodal_prediction import MultimodalEmotionPredictor
import os

def test_multimodal():
    """Test multimodal prediction"""
    
    print("=" * 70)
    print("🧠 MULTIMODAL EMOTION DETECTION TEST")
    print("=" * 70)
    print()
    
    # Initialize predictor
    print("Initializing predictor...")
    predictor = MultimodalEmotionPredictor(use_transformers=False)
    print()
    
    # Find a test audio file
    test_audio_dir = os.path.join('data', 'raw')
    test_file = None
    
    # Try to find a test audio file
    if os.path.exists(test_audio_dir):
        for root, dirs, files in os.walk(test_audio_dir):
            for file in files:
                if file.endswith('.wav'):
                    test_file = os.path.join(root, file)
                    break
            if test_file:
                break
    
    if not test_file:
        print("❌ No test audio files found in data/raw/")
        print("Please add audio files or record one using the Streamlit app!")
        return
    
    print(f"Testing with: {test_file}")
    print("-" * 70)
    print()
    
    # Make prediction
    print("🎵 Analyzing audio...")
    print("📝 Transcribing speech...")
    print("🧠 Combining audio + text analysis...")
    print()
    
    result = predictor.predict(test_file, audio_weight=0.6, text_weight=0.4)
    
    if 'error' in result:
        print(f"❌ Error: {result['error']}")
        return
    
    # Display results - FIRST show what was said
    if result.get('text'):
        print("=" * 70)
        print("🎙️  YOUR VOICE INPUT (TRANSCRIBED)")
        print("=" * 70)
        print()
        print(f"   💬 \"{result['text']}\"")
        print()
        print("=" * 70)
        print()
    
    # THEN show emotion
    print("=" * 70)
    print(f"🎯 EMOTION DETECTED: {result['emotion'].upper()}")
    print(f"   Confidence: {result['confidence']*100:.2f}%")
    print(f"   Mode: {result['mode'].upper()}")
    print("=" * 70)
    print()
    
    # Show breakdown if multimodal
    if result['mode'] == 'multimodal':
        print("-" * 70)
        print("ANALYSIS BREAKDOWN:")
        print("-" * 70)
        
        # Audio prediction
        audio_pred = result['audio_prediction']
        print(f"\n🎵 AUDIO ANALYSIS:")
        print(f"   Emotion: {audio_pred['emotion'].upper()}")
        print(f"   Confidence: {audio_pred['confidence']*100:.2f}%")
        
        # Text prediction
        text_pred = result['text_prediction']
        print(f"\n📄 TEXT ANALYSIS:")
        print(f"   Emotion: {text_pred['emotion'].upper()}")
        print(f"   Confidence: {text_pred['confidence']*100:.2f}%")
        
        # Methods used
        if text_pred.get('methods_used'):
            methods = text_pred['methods_used']
            print(f"\n   Methods used:")
            if methods.get('transformer'):
                print(f"   ✅ Transformers (Advanced AI)")
            if methods.get('nrclex'):
                print(f"   ✅ NRCLex (140K+ word emotion lexicon)")
            if methods.get('vader'):
                print(f"   ✅ VADER (Sentiment analysis)")
            if methods.get('textblob'):
                print(f"   ✅ TextBlob (Sentiment)")
        
        # Agreement
        print()
        if result.get('agreement'):
            print("🤝 Audio and Text predictions AGREE - High confidence!")
        else:
            print("⚠️  Audio and Text predictions DIFFER - Review carefully")
        
        print()
    
    # Show all probabilities
    print("-" * 70)
    print("ALL EMOTION PROBABILITIES:")
    print("-" * 70)
    
    # Sort by probability
    sorted_probs = sorted(result['probabilities'].items(), key=lambda x: x[1], reverse=True)
    
    for emotion, prob in sorted_probs:
        bar = "█" * int(prob * 50)  # Scale to 50 chars
        print(f"{emotion.upper():>10}: {prob*100:5.2f}% {bar}")
    
    print()
    print("=" * 70)
    print("✅ TEST COMPLETE!")
    print("=" * 70)


if __name__ == "__main__":
    test_multimodal()

