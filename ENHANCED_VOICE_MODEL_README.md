# 🎯 Enhanced Voice Training Model

## Overview
The Enhanced Voice Training Model is a comprehensive emotion detection system that analyzes **PITCH patterns**, **SPOKEN WORDS**, and **VOICE characteristics** together to provide the most accurate emotion predictions.

## 🎼 What It Analyzes

### 1. **Pitch Patterns** (25% weight)
Analyzes how high or low you speak and how your pitch changes:

| Emotion | Pitch Characteristics |
|---------|----------------------|
| 😠 **Angry** | High pitch (>200 Hz) + Large variations (>40 Hz) |
| 😊 **Happy** | Medium-high pitch (180-250 Hz) + Moderate variations |
| 😢 **Sad** | Low pitch (<160 Hz) + Small variations (<30 Hz) |
| 😨 **Fear** | High pitch (>220 Hz) + Rapid jumps (>5 jumps) |
| 😐 **Neutral** | Medium pitch (140-200 Hz) + Minimal variations |
| 😲 **Surprise** | Sudden pitch jumps (>8 jumps) |
| 🤢 **Disgust** | Low-medium pitch (130-180 Hz) |

### 2. **Voice Characteristics** (20% weight)
Analyzes HOW you speak:

- **Energy/Loudness**: High energy = angry/fear, Low energy = sad
- **Speaking Rate**: Fast = angry/happy, Slow = sad
- **Voice Quality**: Brightness and clarity
- **Rhythm**: Pauses and tempo

| Emotion | Voice Characteristics |
|---------|----------------------|
| 😠 **Angry** | High energy + Fast rate (>130 BPM) |
| 😊 **Happy** | Medium-high energy + Moderate-fast rate |
| 😢 **Sad** | Low energy + Slow rate (<100 BPM) |
| 😨 **Fear** | High energy + Fast rate + High variation |
| 😐 **Neutral** | Medium energy + Medium rate |

### 3. **Spoken Words** (25% weight)
Analyzes WHAT you say using emotion keywords:

#### Anger Keywords:
- hate, angry, mad, furious, rage, pissed, annoyed
- destroy, break, hurt
- damn, hell, stupid, idiot
- terrible, awful, horrible, frustrated

#### Direct Threat Phrases (Very Strong Anger Trigger):
- "kill you", "destroy you", "hurt you"
- "die", "murder", "attack"

#### Other Emotion Keywords:
- **Happy**: happy, joy, excited, amazing, love, wonderful
- **Sad**: sad, cry, depressed, lonely, hurt, pain
- **Fear**: scared, afraid, terrified, worried, panic
- **Surprise**: wow, omg, amazing, shocked, stunned
- **Disgust**: disgusting, gross, nasty, revolting, sick

### 4. **Audio Features** (30% weight)
Neural network trained on audio features:
- MFCC (Mel-frequency cepstral coefficients)
- Mel-spectrogram
- Chroma features
- Spectral contrast
- And more...

## 🎯 How to Get Specific Emotions

### To Get ANGRY 😠:
1. **Speak with high pitch** (raise your voice)
2. **Speak fast** with high energy
3. **Use anger keywords**: "I hate this!", "This is terrible!", "I'm so angry!"
4. **Use threat phrases**: "I will destroy you!" (strongest trigger)

### To Get HAPPY 😊:
1. **Speak with medium-high pitch**
2. **Speak at moderate-fast pace**
3. **Use happy keywords**: "I'm so happy!", "This is amazing!", "I love this!"

### To Get SAD 😢:
1. **Speak with low pitch** (lower your voice)
2. **Speak slowly** with low energy
3. **Use sad keywords**: "I'm so sad", "I feel lonely", "This hurts"

### To Get FEAR 😨:
1. **Speak with high pitch**
2. **Make rapid pitch changes**
3. **Use fear keywords**: "I'm scared", "This is terrifying", "I'm afraid"

### To Get SURPRISE 😲:
1. **Make sudden pitch jumps**
2. **Use surprise keywords**: "Wow!", "OMG!", "I can't believe this!"

## 📊 Weighting System

The final emotion is determined by combining all four analyses:

```
Final Emotion = (30% × Audio Model) + 
                (25% × Pitch Patterns) + 
                (20% × Voice Characteristics) + 
                (25% × Word Content)
```

## 🚀 Usage

### In Python:
```python
from enhanced_voice_predictor import EnhancedVoicePredictor

# Create predictor
predictor = EnhancedVoicePredictor()

# Predict emotion
result = predictor.predict("path/to/audio.wav")

# View results
print(f"Emotion: {result['emotion']}")
print(f"Confidence: {result['confidence']*100:.2f}%")

# View detailed breakdown
print("\nBreakdown:")
print(f"Pitch: {result['breakdown']['pitch_analysis']['pitch_level']}")
print(f"Voice: {result['breakdown']['voice_characteristics']['energy_level']}")
print(f"Words: {result['breakdown']['word_content']['text']}")
```

### In Streamlit App:
1. Run `streamlit run app.py`
2. Upload audio file or record live
3. Select **"🎯 Enhanced Voice Training (Pitch + Words + Voice)"**
4. Click "Analyze Emotion"
5. View comprehensive breakdown!

## 🎤 Tips for Best Results

1. **Speak clearly** into the microphone
2. **Use emotion keywords** that match your intended emotion
3. **Vary your pitch** appropriately (high for anger/fear, low for sad)
4. **Adjust your speaking rate** (fast for anger/happy, slow for sad)
5. **Speak with appropriate energy** (loud for anger, soft for sad)
6. **Ensure good audio quality** (reduce background noise)

## 📈 Accuracy

The Enhanced Voice Training Model provides the most comprehensive analysis by combining:
- Neural network predictions (91% accuracy)
- Pitch pattern recognition
- Voice characteristic analysis
- Natural language processing for words

This multi-modal approach provides more reliable and explainable emotion predictions!

## 🔧 Requirements

```bash
pip install librosa numpy speech_recognition soundfile
pip install vaderSentiment NRCLex  # For word analysis
pip install tensorflow scikit-learn  # For audio model
```

## 📝 Example Output

```
🎯 ENHANCED VOICE TRAINING MODEL - COMPREHENSIVE ANALYSIS
============================================================

1️⃣  Running Audio Model (Neural Network)...
   ✅ Audio Model: ANGRY (85.3%)

2️⃣  Analyzing Pitch Patterns...
  🎵 Pitch Analysis:
     Mean: 245.3 Hz (high)
     Variation: 52.1 Hz (high)
     Range: 180.5 Hz
     Jumps: 7
   ✅ Pitch suggests: ANGRY

3️⃣  Analyzing Voice Characteristics...
  🎤 Voice Characteristics:
     Energy: high (0.095)
     Speaking Rate: fast (145.2 BPM)
     Voice Brightness: 2850.3 Hz
   ✅ Voice suggests: ANGRY

4️⃣  Detecting and Analyzing Words...
  🔥 Detected 2 anger keywords
   ✅ Words suggest: ANGRY (92.5%)
   📝 Transcribed: "i hate this so much"

5️⃣  Combining All Analyses...

============================================================
🎯 FINAL PREDICTION: ANGRY
   Confidence: 89.75%
============================================================
```

## 🎓 Understanding the Results

The model shows you:
- **Final emotion** with confidence score
- **Pitch analysis**: What your voice pitch reveals
- **Voice characteristics**: How your speaking style indicates emotion
- **Word content**: What your words suggest
- **Audio model**: What the neural network predicts
- **Combined probabilities**: All emotion scores

This transparency helps you understand WHY the model made its prediction!
