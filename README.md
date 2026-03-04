# 🎯 EMOTION: Enhanced Voice Training Model

## 📖 Overview
The **Enhanced Voice Training Model** is a comprehensive, multi-modal emotion detection system. It goes beyond simple acoustic analysis by evaluating **Pitch patterns**, **Spoken words**, **Voice characteristics**, and **Neural network features (Audio Model)** simultaneously. This holistic approach ensures highly reliable and accurate emotion predictions while providing explainable insights into *why* a prediction was made.

## ✨ Key Features
- **Multi-modal Analysis**: Combines 4 different methods for robust detection even if one method fails.
- **Explainable AI**: Displays a comprehensive breakdown of the results so you understand the contribution of pitch, energy, and words to the final prediction.
- **7 Detectable Emotions**: 😠 Angry, 😊 Happy, 😢 Sad, 😨 Fear, 😲 Surprise, 😐 Neutral, 🤢 Disgust.
- **Flexible Usage**: Includes a Streamlit Web App, Python API, and Command Line interface.

---

## 🎼 The 4 Pillars of Analysis

The model calculates the final emotion prediction using a weighted combination:

1. **Audio Model (Neural Network) - 30% Weight**
   - Uses a neural network trained on MFCC, Mel-spectrogram, Chroma features, and Spectral contrast.
2. **Pitch Patterns - 25% Weight**
   - Analyzes mean pitch, variations, and sudden jumps. (e.g., High pitch with large variations indicates Anger).
3. **Voice Characteristics - 20% Weight**
   - Evaluates energy (loudness), speaking rate (tempo), and voice quality (brightness/clarity). 
4. **Spoken Words (NLP) - 25% Weight**
   - Transcribes speech payload and applies sentiment/keyword analysis (detecting words like "hate", "happy", "scared", or direct threat phrases).

---

## 🚀 Quick Start & Installation

### 1. Prerequisites
Ensure you have Python installed. The project runs best with the required dependencies installed.

```bash
# Clone the repository (if applicable)
# git clone <repository-url>
# cd EMOTION

# Install dependencies
pip install -r requirements.txt
```

### 2. Usage Modes

#### 🌐 Streamlit Web App (Easiest)
Run the fully interactive web interface:
```bash
streamlit run app.py
```
1. Select the **"🎯 Enhanced Voice Training (Pitch + Words + Voice)"** mode.
2. Upload your audio file or record live.
3. Click "Analyze Emotion" to see the comprehensive breakdown!

#### 🐍 Python API
You can easily integrate the predictor into your own Python code:
```python
from enhanced_voice_predictor import EnhancedVoicePredictor

# Initialize the predictor
predictor = EnhancedVoicePredictor()

# Run the prediction
result = predictor.predict("path/to/your_audio.wav")

# View the results
print(f"Final Emotion: {result['emotion']}")
print(f"Confidence: {result['confidence']*100:.2f}%")

# See the breakdown of why the prediction was made
print(f"Detected Words: {result['breakdown']['word_content']['text']}")
```

#### 💻 Command Line Interface
Analyze an audio file directly from the terminal:
```bash
python test_enhanced_model.py path/to/your_audio.wav
```

---

## 🎭 How to Emulate Specific Emotions
If you're using this model for voice training, here is a quick guide on how to trigger different emotions:

- 😠 **Angry**: Speak loudly (high energy), speak fast, raise your pitch, and use anger keywords ("hate", "terrible") or threat phrases.
- 😊 **Happy**: Speak with a medium-high pitch, moderate-fast pace, and use positive keywords ("amazing", "love").
- 😢 **Sad**: Lower your voice (low pitch), speak slowly, low energy, and use sad keywords ("lonely", "hurt").
- 😨 **Fear**: High pitch, rapid pitch changes, high energy, and fear keywords ("scared", "terrified").
- 😲 **Surprise**: Make sudden pitch jumps and use surprise terminology ("Wow!", "OMG!").

---

## 🛠 Project Structure
- `app.py`: Streamlit User Interface.
- `enhanced_voice_predictor.py`: The core predictor class combining all four analysis pillars.
- `test_enhanced_model.py`: Command-line testing script.
- `requirements.txt`: Python package dependencies.
- `QUICK_START_GUIDE.md` & `ENHANCED_VOICE_MODEL_README.md`: Advanced reference documentations.

Enjoy exploring human emotions through voice with the **Enhanced Voice Training Model**! 🎉
