"""
Test script for Enhanced Voice Training Model
Demonstrates how pitch, voice characteristics, and words work together
"""

from enhanced_voice_predictor import EnhancedVoicePredictor
import sys

def print_detailed_results(result):
    """Print detailed analysis results"""
    
    print("\n" + "="*70)
    print("📊 DETAILED ANALYSIS RESULTS")
    print("="*70)
    
    # Final prediction
    print(f"\n🎯 FINAL EMOTION: {result['emotion'].upper()}")
    print(f"   Confidence: {result['confidence']*100:.2f}%")
    
    # Top 3 predictions
    print("\n🏆 TOP 3 PREDICTIONS:")
    for i, (emotion, prob) in enumerate(result['top_3'], 1):
        bar = "█" * int(prob * 50)
        print(f"   {i}. {emotion.upper():12s} {bar} {prob*100:.2f}%")
    
    # Breakdown
    breakdown = result['breakdown']
    
    print("\n" + "="*70)
    print("🔍 ANALYSIS BREAKDOWN")
    print("="*70)
    
    # 1. Audio Model
    print(f"\n1️⃣  AUDIO MODEL (Weight: {breakdown['audio_model']['weight']*100:.0f}%)")
    print(f"   Prediction: {breakdown['audio_model']['emotion'].upper()}")
    print(f"   Confidence: {breakdown['audio_model']['confidence']*100:.2f}%")
    
    # 2. Pitch Analysis
    print(f"\n2️⃣  PITCH ANALYSIS (Weight: {breakdown['pitch_analysis']['weight']*100:.0f}%)")
    print(f"   Pitch Level: {breakdown['pitch_analysis']['pitch_level'].title()}")
    print(f"   Mean Pitch: {breakdown['pitch_analysis']['pitch_mean']:.1f} Hz")
    
    if breakdown['pitch_analysis']['indicators']:
        print("   Emotion Indicators:")
        for emotion, score in breakdown['pitch_analysis']['indicators'].items():
            print(f"      • {emotion.title()}: {score*100:.0f}%")
    else:
        print("   No strong pitch indicators")
    
    # 3. Voice Characteristics
    print(f"\n3️⃣  VOICE CHARACTERISTICS (Weight: {breakdown['voice_characteristics']['weight']*100:.0f}%)")
    print(f"   Energy Level: {breakdown['voice_characteristics']['energy_level'].title()}")
    print(f"   Speaking Rate: {breakdown['voice_characteristics']['speaking_rate'].title()}")
    
    if breakdown['voice_characteristics']['indicators']:
        print("   Emotion Indicators:")
        for emotion, score in breakdown['voice_characteristics']['indicators'].items():
            print(f"      • {emotion.title()}: {score*100:.0f}%")
    else:
        print("   No strong voice indicators")
    
    # 4. Word Content
    print(f"\n4️⃣  WORD CONTENT (Weight: {breakdown['word_content']['weight']*100:.0f}%)")
    if breakdown['word_content']['text']:
        print(f"   Transcribed Text: \"{breakdown['word_content']['text']}\"")
        print(f"   Emotion: {breakdown['word_content']['emotion'].upper()}")
        print(f"   Confidence: {breakdown['word_content']['confidence']*100:.2f}%")
    else:
        print("   No words detected (audio only)")
    
    print("\n" + "="*70)


def main():
    """Main test function"""
    
    if len(sys.argv) < 2:
        print("Usage: python test_enhanced_model.py <audio_file_path>")
        print("\nExample:")
        print("  python test_enhanced_model.py recording.wav")
        return
    
    audio_path = sys.argv[1]
    
    print("\n🎯 Testing Enhanced Voice Training Model")
    print("="*70)
    print(f"Audio file: {audio_path}")
    
    try:
        # Create predictor
        print("\n📦 Loading Enhanced Voice Training Model...")
        predictor = EnhancedVoicePredictor()
        
        # Predict
        print("\n🔍 Analyzing audio...")
        result = predictor.predict(audio_path)
        
        if 'error' in result:
            print(f"\n❌ Error: {result['error']}")
            return
        
        # Print detailed results
        print_detailed_results(result)
        
        # Additional insights
        print("\n💡 INSIGHTS:")
        
        # Check agreement between methods
        audio_emotion = result['breakdown']['audio_model']['emotion']
        word_emotion = result['breakdown']['word_content']['emotion']
        
        if word_emotion and word_emotion != 'none':
            if audio_emotion == word_emotion == result['emotion']:
                print("   ✅ All methods agree - Very high confidence!")
            elif audio_emotion == result['emotion']:
                print("   ⚠️  Audio and pitch/voice agree, but words differ")
            elif word_emotion == result['emotion']:
                print("   ⚠️  Words and pitch/voice agree, but audio differs")
            else:
                print("   ⚠️  Mixed signals from different methods")
        
        # Pitch insights
        pitch_level = result['breakdown']['pitch_analysis']['pitch_level']
        if pitch_level == 'high':
            print("   🎼 High pitch detected - suggests anger, fear, or excitement")
        elif pitch_level == 'low':
            print("   🎼 Low pitch detected - suggests sadness or calmness")
        
        # Voice insights
        energy = result['breakdown']['voice_characteristics']['energy_level']
        rate = result['breakdown']['voice_characteristics']['speaking_rate']
        
        if energy == 'high' and rate == 'fast':
            print("   🎤 High energy + fast speech - suggests anger or excitement")
        elif energy == 'low' and rate == 'slow':
            print("   🎤 Low energy + slow speech - suggests sadness or calmness")
        
        print("\n" + "="*70)
        print("✅ Analysis complete!")
        print("="*70 + "\n")
        
    except Exception as e:
        print(f"\n❌ Error during analysis: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
