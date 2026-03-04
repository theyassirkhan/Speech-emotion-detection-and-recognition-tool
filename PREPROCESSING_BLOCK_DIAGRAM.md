# Audio Preprocessing Block Diagram & Explanation
## Speech Emotion Recognition System

---

## 📊 COMPLETE PREPROCESSING PIPELINE BLOCK DIAGRAM

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         INPUT SOURCES                                        │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐   │
│  │ Upload Audio │  │ Live Record  │  │ Text Input   │  │ Dataset Files│   │
│  │  (.wav/.mp3) │  │ (Microphone) │  │   (Text)     │  │  (Training)  │   │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘   │
└─────────┼──────────────────┼──────────────────┼──────────────────┼──────────┘
          │                  │                  │                  │
          ▼                  ▼                  ▼                  ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STEP 1: AUDIO LOADING & NORMALIZATION                    │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │  librosa.load(file_path, sr=22050, duration=3.0)                      │  │
│  │  • Sample Rate: 22050 Hz (config.SAMPLE_RATE)                         │  │
│  │  • Duration: 3 seconds (config.DURATION)                              │  │
│  │  • Output: Audio waveform array + sample rate                         │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────┬───────────────────────────────────────┘
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STEP 2: AUDIO PADDING (if needed)                         │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │  if len(audio) < sr * duration:                                       │  │
│  │      audio = np.pad(audio, (0, sr*duration - len(audio)))             │  │
│  │  • Ensures all audio clips are exactly 3 seconds                      │  │
│  │  • Pads with zeros if audio is shorter                                │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────┬───────────────────────────────────────┘
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STEP 3: FEATURE EXTRACTION (8 Types)                      │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │ 1️⃣ MFCC (Mel-Frequency Cepstral Coefficients)                          │ │
│  │    • n_mfcc = 40 (config.N_MFCC)                                       │ │
│  │    • hop_length = 512 (config.HOP_LENGTH)                              │ │
│  │    • Extract: Mean & Std → 80 features (40 mean + 40 std)              │ │
│  │    • Captures: Spectral envelope, voice timbre                         │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │ 2️⃣ Chroma Features (Pitch Class)                                        │ │
│  │    • librosa.feature.chroma_stft()                                     │ │
│  │    • Extract: Mean & Std → 24 features (12 mean + 12 std)              │ │
│  │    • Captures: Harmonic content, pitch distribution                    │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │ 3️⃣ Mel-Spectrogram                                                      │ │
│  │    • n_mels = 128 (config.N_MELS)                                      │ │
│  │    • Extract: Mean & Std → 256 features (128 mean + 128 std)           │ │
│  │    • Captures: Frequency distribution over time                        │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │ 4️⃣ Spectral Contrast                                                    │ │
│  │    • librosa.feature.spectral_contrast()                               │ │
│  │    • Extract: Mean & Std → 14 features (7 mean + 7 std)                │ │
│  │    • Captures: Spectral peaks vs valleys                               │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │ 5️⃣ Tonnetz (Tonal Centroid Features)                                    │ │
│  │    • librosa.feature.tonnetz()                                         │ │
│  │    • Extract: Mean & Std → 12 features (6 mean + 6 std)                │ │
│  │    • Captures: Harmonic relationships, tonality                        │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │ 6️⃣ Zero Crossing Rate (ZCR)                                             │ │
│  │    • librosa.feature.zero_crossing_rate()                              │ │
│  │    • Extract: Mean & Std → 2 features                                  │ │
│  │    • Captures: Noisiness, percussiveness                               │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │ 7️⃣ RMS Energy                                                           │ │
│  │    • librosa.feature.rms()                                             │ │
│  │    • Extract: Mean & Std → 2 features                                  │ │
│  │    • Captures: Loudness, intensity                                     │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │ 8️⃣ Pitch (Fundamental Frequency)                                        │ │
│  │    • librosa.piptrack()                                                │ │
│  │    • Extract: Mean & Std → 2 features                                  │ │
│  │    • Captures: Voice pitch, intonation                                 │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                                                              │
│  TOTAL FEATURES: 80+24+256+14+12+2+2+2 = 392 features                       │
└─────────────────────────────────────┬───────────────────────────────────────┘
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STEP 4: FEATURE CONCATENATION                             │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │  features = np.array([mfcc_mean, mfcc_std, chroma_mean, ...])         │  │
│  │  • Shape: (392,) - Single 1D feature vector                           │  │
│  │  • All features concatenated into one array                           │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────┬───────────────────────────────────────┘
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STEP 5: FEATURE RESHAPING                                 │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │  features = features.reshape(1, -1)                                   │  │
│  │  • Shape: (1, 392) - Batch format for model                           │  │
│  │  • Prepares for batch processing                                      │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────┬───────────────────────────────────────┘
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STEP 6: FEATURE SCALING (Normalization)                   │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │  features = scaler.transform(features)                                │  │
│  │  • Uses StandardScaler (fitted during training)                       │  │
│  │  • Formula: z = (x - mean) / std                                      │  │
│  │  • Normalizes all features to same scale                              │  │
│  │  • Shape: (1, 392) - Scaled features                                  │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────┬───────────────────────────────────────┘
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STEP 7: MODEL PREDICTION                                  │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │  predictions = model.predict(features, verbose=0)                     │  │
│  │  • Input: (1, 392) scaled features                                    │  │
│  │  • Model: Neural Network (Hybrid/CNN-LSTM)                            │  │
│  │  • Output: (1, 7) probability distribution                            │  │
│  │  • 7 emotions: angry, disgust, fear, happy, neutral, sad, surprise    │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────┬───────────────────────────────────────┘
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STEP 8: POST-PROCESSING & OUTPUT                          │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │  predicted_idx = np.argmax(predictions[0])                            │  │
│  │  predicted_emotion = emotion_labels[predicted_idx]                    │  │
│  │  confidence = predictions[0][predicted_idx]                           │  │
│  │                                                                        │  │
│  │  OUTPUT:                                                               │  │
│  │  {                                                                     │  │
│  │    'emotion': 'happy',                                                 │  │
│  │    'confidence': 0.9234,                                               │  │
│  │    'probabilities': {angry: 0.02, disgust: 0.01, ...},                │  │
│  │    'top_3': [(happy, 0.92), (surprise, 0.04), ...]                    │  │
│  │  }                                                                     │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🔍 DETAILED EXPLANATION OF INPUT & PREPROCESSING

### **1. INPUT SOURCES**

The system accepts 4 types of inputs:

#### **A. Upload Audio File** (Tab 1)
- **Supported Formats**: WAV, MP3, FLAC, OGG, M4A
- **Process Flow**:
  ```python
  uploaded_file = st.file_uploader("Choose an audio file", type=['wav', 'mp3', ...])
  # Save to temporary file
  with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
      tmp_file.write(uploaded_file.getvalue())
      tmp_path = tmp_file.name
  ```
- **User Actions**: Upload → Play → Analyze

#### **B. Live Recording** (Tab 2)
- **Recording Method**: Microphone via `sounddevice` library
- **Process Flow**:
  ```python
  sample_rate = 22050  # config.SAMPLE_RATE
  audio = sd.rec(int(duration * sample_rate), 
                 samplerate=sample_rate, 
                 channels=1, 
                 dtype='float32')
  sd.wait()  # Wait for recording to complete
  # Save to temporary WAV file
  sf.write(tmp_path, audio, sample_rate)
  ```
- **Duration**: 1-10 seconds (default: 3 seconds)
- **User Actions**: Start Recording → Speak → Auto-stop → Analyze

#### **C. Text Input** (Tab 3)
- **Input Type**: Plain text string
- **Process Flow**:
  ```python
  text_input = st.text_area("Enter text to analyze:", ...)
  # Directly analyzed by multimodal predictor
  result = multimodal_predictor.analyze_text_emotion(text_input)
  ```
- **No Audio Preprocessing**: Text goes directly to NLP models
- **User Actions**: Type text → Analyze

#### **D. Dataset Files** (Training)
- **Dataset Types**: RAVDESS, TESS, SAVEE
- **File Naming Conventions**:
  - **RAVDESS**: `03-01-01-01-01-01-01.wav` (3rd digit = emotion code)
  - **TESS**: `OAF_back_angry.wav` (emotion in filename)
  - **SAVEE**: `DC_a01.wav` (letter code: a=angry, h=happy, etc.)
- **Process Flow**:
  ```python
  for file_path in audio_files:
      emotion = get_emotion_from_filename(filename, dataset_type)
      features = extract_features(file_path)
      X.append(features)
      y.append(emotion_code)
  ```

---

### **2. AUDIO LOADING & NORMALIZATION**

**Function**: `librosa.load(file_path, sr=22050, duration=3.0)`

**Parameters**:
- `sr=22050`: Sample rate (22,050 samples per second)
  - Standard for speech processing
  - Balances quality vs computational cost
- `duration=3.0`: Extract first 3 seconds
  - Consistent input length for neural network
  - Sufficient for emotion detection

**Output**:
- `audio`: NumPy array of audio samples
- `sample_rate`: Actual sample rate (22050)

**Example**:
```python
# Input: audio.wav (5 seconds, 44100 Hz)
audio, sr = librosa.load('audio.wav', sr=22050, duration=3.0)
# Output: audio.shape = (66150,)  # 22050 * 3 = 66150 samples
```

---

### **3. AUDIO PADDING**

**Purpose**: Ensure all audio clips are exactly 3 seconds

**Process**:
```python
if len(audio) < sr * duration:
    audio = np.pad(audio, (0, sr * duration - len(audio)))
```

**Why Needed**:
- Neural networks require fixed input size
- Short audio clips need padding to reach 3 seconds
- Padding with zeros at the end

**Example**:
```python
# Audio is 2 seconds (44100 samples)
# Need: 3 seconds (66150 samples)
# Pad: 66150 - 44100 = 22050 zeros at end
audio = [original_samples...] + [0, 0, 0, ..., 0]  # 22050 zeros
```

---

### **4. FEATURE EXTRACTION (8 Types)**

#### **4.1 MFCC (Mel-Frequency Cepstral Coefficients)**
- **What it captures**: Spectral envelope, voice timbre
- **Parameters**: `n_mfcc=40`, `hop_length=512`
- **Output**: 40 coefficients per time frame
- **Statistics**: Mean & Std → **80 features**
- **Why important**: Best represents human voice characteristics

```python
mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40, hop_length=512)
# Shape: (40, time_frames)
mfcc_mean = np.mean(mfcc, axis=1)  # (40,)
mfcc_std = np.std(mfcc, axis=1)    # (40,)
features.extend(mfcc_mean)  # Add 40 features
features.extend(mfcc_std)   # Add 40 features
```

#### **4.2 Chroma Features**
- **What it captures**: Pitch class distribution, harmonic content
- **Output**: 12 pitch classes (C, C#, D, ..., B)
- **Statistics**: Mean & Std → **24 features**
- **Why important**: Captures emotional tone through pitch

```python
chroma = librosa.feature.chroma_stft(y=audio, sr=sr, hop_length=512)
# Shape: (12, time_frames)
chroma_mean = np.mean(chroma, axis=1)  # (12,)
chroma_std = np.std(chroma, axis=1)    # (12,)
```

#### **4.3 Mel-Spectrogram**
- **What it captures**: Frequency distribution over time
- **Parameters**: `n_mels=128`
- **Output**: 128 mel-frequency bins
- **Statistics**: Mean & Std → **256 features**
- **Why important**: Represents how humans perceive sound

```python
mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128, hop_length=512)
# Shape: (128, time_frames)
mel_mean = np.mean(mel, axis=1)  # (128,)
mel_std = np.std(mel, axis=1)    # (128,)
```

#### **4.4 Spectral Contrast**
- **What it captures**: Difference between peaks and valleys in spectrum
- **Output**: 7 frequency bands
- **Statistics**: Mean & Std → **14 features**
- **Why important**: Distinguishes emotional intensity

```python
contrast = librosa.feature.spectral_contrast(y=audio, sr=sr, hop_length=512)
# Shape: (7, time_frames)
contrast_mean = np.mean(contrast, axis=1)  # (7,)
contrast_std = np.std(contrast, axis=1)    # (7,)
```

#### **4.5 Tonnetz (Tonal Centroid Features)**
- **What it captures**: Harmonic relationships, tonality
- **Output**: 6 tonal dimensions
- **Statistics**: Mean & Std → **12 features**
- **Why important**: Captures musical/emotional harmony

```python
tonnetz = librosa.feature.tonnetz(y=audio, sr=sr, hop_length=512)
# Shape: (6, time_frames)
tonnetz_mean = np.mean(tonnetz, axis=1)  # (6,)
tonnetz_std = np.std(tonnetz, axis=1)    # (6,)
```

#### **4.6 Zero Crossing Rate (ZCR)**
- **What it captures**: How often signal crosses zero
- **Output**: Single value per time frame
- **Statistics**: Mean & Std → **2 features**
- **Why important**: Indicates noisiness, percussiveness (anger, fear)

```python
zcr = librosa.feature.zero_crossing_rate(y=audio, hop_length=512)
# Shape: (1, time_frames)
zcr_mean = np.mean(zcr)  # Scalar
zcr_std = np.std(zcr)    # Scalar
```

#### **4.7 RMS Energy**
- **What it captures**: Root Mean Square energy (loudness)
- **Output**: Single value per time frame
- **Statistics**: Mean & Std → **2 features**
- **Why important**: Emotional intensity (loud = angry, soft = sad)

```python
rms = librosa.feature.rms(y=audio, hop_length=512)
# Shape: (1, time_frames)
rms_mean = np.mean(rms)  # Scalar
rms_std = np.std(rms)    # Scalar
```

#### **4.8 Pitch (Fundamental Frequency)**
- **What it captures**: Voice pitch, intonation
- **Output**: Pitch values over time
- **Statistics**: Mean & Std → **2 features**
- **Why important**: High pitch = excitement/fear, low pitch = sadness

```python
pitches, magnitudes = librosa.piptrack(y=audio, sr=sr, hop_length=512)
# Filter out zero pitches
pitch_mean = np.mean(pitches[pitches > 0])
pitch_std = np.std(pitches[pitches > 0])
```

---

### **5. FEATURE CONCATENATION**

**Purpose**: Combine all features into single vector

```python
features = []
features.extend(mfcc_mean)      # 40 features
features.extend(mfcc_std)       # 40 features
features.extend(chroma_mean)    # 12 features
features.extend(chroma_std)     # 12 features
features.extend(mel_mean)       # 128 features
features.extend(mel_std)        # 128 features
features.extend(contrast_mean)  # 7 features
features.extend(contrast_std)   # 7 features
features.extend(tonnetz_mean)   # 6 features
features.extend(tonnetz_std)    # 6 features
features.extend([zcr_mean, zcr_std])  # 2 features
features.extend([rms_mean, rms_std])  # 2 features
features.extend([pitch_mean, pitch_std])  # 2 features

features = np.array(features)  # Shape: (392,)
```

**Total Features**: 80 + 24 + 256 + 14 + 12 + 2 + 2 + 2 = **392 features**

---

### **6. FEATURE RESHAPING**

**Purpose**: Convert to batch format for model

```python
features = features.reshape(1, -1)
# Before: (392,)
# After:  (1, 392)
```

**Why**: Neural networks expect batch dimension (batch_size, features)

---

### **7. FEATURE SCALING (Normalization)**

**Purpose**: Normalize all features to same scale

```python
features = scaler.transform(features)
# Uses StandardScaler fitted during training
# Formula: z = (x - mean) / std
```

**Why Important**:
- Different features have different ranges
- MFCC: -50 to 50
- RMS: 0.001 to 0.1
- Pitch: 0 to 500 Hz
- Scaling ensures all features contribute equally

**Example**:
```python
# Before scaling:
features = [45.2, 0.003, 234.5, ...]  # Different scales

# After scaling:
features = [1.23, -0.45, 0.89, ...]  # All around 0, std=1
```

---

### **8. MODEL PREDICTION**

**Process**:
```python
predictions = model.predict(features, verbose=0)
# Input:  (1, 392) scaled features
# Output: (1, 7) probability distribution
# Example: [[0.02, 0.01, 0.03, 0.89, 0.02, 0.01, 0.02]]
#           [angry, disgust, fear, happy, neutral, sad, surprise]
```

**Model Architecture**:
- **Hybrid Model**: CNN + LSTM layers
- **Accuracy**: 91% (improved) vs 70% (original)
- **Output**: Softmax probabilities for 7 emotions

---

### **9. POST-PROCESSING**

**Extract Results**:
```python
predicted_idx = np.argmax(predictions[0])  # Index of highest probability
predicted_emotion = emotion_labels[predicted_idx]  # 'happy'
confidence = predictions[0][predicted_idx]  # 0.89

# Create probability dictionary
probabilities = {
    'angry': 0.02,
    'disgust': 0.01,
    'fear': 0.03,
    'happy': 0.89,  # ← Highest
    'neutral': 0.02,
    'sad': 0.01,
    'surprise': 0.02
}

# Sort and get top 3
top_3 = [('happy', 0.89), ('fear', 0.03), ('angry', 0.02)]
```

**Final Output**:
```python
{
    'emotion': 'happy',
    'confidence': 0.89,
    'probabilities': {...},
    'top_3': [('happy', 0.89), ('fear', 0.03), ('angry', 0.02)]
}
```

---

## 📈 FEATURE IMPORTANCE BREAKDOWN

| Feature Type | Count | Importance | What It Captures |
|-------------|-------|------------|------------------|
| **MFCC** | 80 | ⭐⭐⭐⭐⭐ | Voice timbre, spectral envelope |
| **Mel-Spectrogram** | 256 | ⭐⭐⭐⭐⭐ | Frequency distribution |
| **Chroma** | 24 | ⭐⭐⭐⭐ | Pitch, harmonic content |
| **Spectral Contrast** | 14 | ⭐⭐⭐ | Emotional intensity |
| **Tonnetz** | 12 | ⭐⭐⭐ | Harmonic relationships |
| **Pitch** | 2 | ⭐⭐⭐⭐ | Voice intonation |
| **RMS Energy** | 2 | ⭐⭐⭐⭐ | Loudness, intensity |
| **Zero Crossing Rate** | 2 | ⭐⭐⭐ | Noisiness |

---

## 🎯 KEY CONFIGURATION PARAMETERS

```python
# From config.py
SAMPLE_RATE = 22050      # Audio sample rate (Hz)
DURATION = 3.0           # Audio duration (seconds)
N_MFCC = 40              # Number of MFCC coefficients
N_MELS = 128             # Number of mel-frequency bins
HOP_LENGTH = 512         # Hop length for STFT

EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
```

---

## 🔄 COMPLETE DATA FLOW SUMMARY

```
Audio File (3 sec, 22050 Hz)
    ↓
Load & Normalize (66150 samples)
    ↓
Extract 8 Feature Types
    ↓
Concatenate (392 features)
    ↓
Reshape (1, 392)
    ↓
Scale/Normalize
    ↓
Neural Network Prediction
    ↓
Softmax Output (7 probabilities)
    ↓
Emotion + Confidence
```

---

## 💡 WHY THIS PREPROCESSING WORKS

1. **Comprehensive Features**: 392 features capture all aspects of voice emotion
2. **Time-Domain + Frequency-Domain**: Both temporal and spectral information
3. **Statistical Aggregation**: Mean & Std capture variation over time
4. **Normalization**: Ensures fair contribution from all features
5. **Fixed Length**: Padding ensures consistent input size
6. **Proven Accuracy**: 91% accuracy on test data

---

## 🚀 OPTIMIZATION TECHNIQUES

1. **Caching**: `@st.cache_resource` for model loading
2. **Batch Processing**: Reshape for efficient prediction
3. **Error Handling**: Try-catch blocks for robustness
4. **Progress Indicators**: User feedback during processing
5. **Temporary Files**: Clean up after processing

---

**Created**: 2025  
**System**: Speech Emotion Recognition  
**Accuracy**: 91% (Hybrid Model)  
**Features**: 392 audio features  
**Emotions**: 7 classes
