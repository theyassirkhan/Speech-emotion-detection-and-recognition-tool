# 🚀 Quick Start Guide - Enhanced Voice Training Model

## 🎯 How to Get Each Emotion

### 😠 ANGRY
- **Pitch**: HIGH (raise voice)
- **Energy**: HIGH (speak loudly)
- **Speed**: FAST
- **Words**: "I hate this!", "I'm angry!", "This is terrible!", "I will destroy you!"

### 😊 HAPPY
- **Pitch**: MEDIUM-HIGH (cheerful)
- **Energy**: MEDIUM-HIGH
- **Speed**: MODERATE-FAST
- **Words**: "I'm happy!", "This is amazing!", "I love this!"

### 😢 SAD
- **Pitch**: LOW (lower voice)
- **Energy**: LOW (speak softly)
- **Speed**: SLOW
- **Words**: "I'm sad", "I feel lonely", "This hurts"

### 😨 FEAR
- **Pitch**: HIGH (nervous)
- **Energy**: HIGH
- **Speed**: FAST with variations
- **Words**: "I'm scared!", "This is terrifying!", "I'm afraid!"

### 😲 SURPRISE
- **Pitch**: SUDDEN JUMPS
- **Energy**: VARIABLE
- **Speed**: VARIABLE
- **Words**: "Wow!", "OMG!", "Amazing!", "I can't believe this!"

### 😐 NEUTRAL
- **Pitch**: MEDIUM (normal)
- **Energy**: MEDIUM
- **Speed**: MEDIUM
- **Words**: Neutral statements without emotion keywords

### 🤢 DISGUST
- **Pitch**: LOW-MEDIUM
- **Energy**: VARIABLE
- **Speed**: VARIABLE
- **Words**: "Disgusting!", "Gross!", "Revolting!"

## 🚀 Usage

### Streamlit App:
```bash
streamlit run app.py
```
Then select "🎯 Enhanced Voice Training" mode

### Python:
```python
from enhanced_voice_predictor import EnhancedVoicePredictor
predictor = EnhancedVoicePredictor()
result = predictor.predict("audio.wav")
print(f"Emotion: {result['emotion']}")
```

### Command Line:
```bash
python test_enhanced_model.py audio.wav
```

## 📊 What Gets Analyzed

1. **Pitch Patterns** (25%) - How high/low you speak
2. **Voice Characteristics** (20%) - Energy and speaking rate
3. **Spoken Words** (25%) - Emotion keywords
4. **Audio Model** (30%) - Neural network features

## 💡 Tips

✅ Speak clearly
✅ Use emotion keywords
✅ Match pitch to emotion
✅ Adjust speaking rate
✅ Control energy level
