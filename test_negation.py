"""
Test script to verify negation handling in emotion detection
"""

from multimodal_prediction import MultimodalEmotionPredictor

# Initialize predictor
print("Initializing predictor...")
predictor = MultimodalEmotionPredictor(use_transformers=False)

# Test cases with negations
test_cases = [
    "I am happy",
    "I am not happy",
    "I am not happy at all",
    "I am angry",
    "I am not angry",
    "I am sad",
    "I am not sad",
    "I am scared",
    "I am not scared",
]

print("\n" + "="*70)
print("TESTING NEGATION HANDLING")
print("="*70)

for text in test_cases:
    print(f"\n📝 Text: '{text}'")
    result = predictor.analyze_text_emotion(text)
    
    if result:
        print(f"   Emotion: {result['emotion'].upper()}")
        print(f"   Confidence: {result['confidence']*100:.2f}%")
        
        # Show top 3 probabilities
        sorted_probs = sorted(result['probabilities'].items(), key=lambda x: x[1], reverse=True)
        print(f"   Top 3:")
        for i, (emotion, prob) in enumerate(sorted_probs[:3], 1):
            print(f"      {i}. {emotion.capitalize()}: {prob*100:.2f}%")
    else:
        print("   ❌ Failed to analyze")
    
    print("-" * 70)

print("\n✅ Test complete!")
