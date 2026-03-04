"""
Audio preprocessing module for Speech Emotion Recognition
Extracts features from audio files including MFCC, pitch, energy, etc.
"""

import os
import librosa
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import pickle
import config
from tqdm import tqdm


def extract_features(file_path, sr=config.SAMPLE_RATE, duration=config.DURATION):
    """
    Extract comprehensive features from audio file
    
    Args:
        file_path: Path to audio file
        sr: Sample rate
        duration: Duration to extract (in seconds)
    
    Returns:
        Concatenated feature vector
    """
    try:
        # Load audio file
        audio, sample_rate = librosa.load(file_path, sr=sr, duration=duration)
        
        # Pad if necessary
        if len(audio) < sr * duration:
            audio = np.pad(audio, (0, sr * duration - len(audio)))
        
        features = []
        
        # 1. MFCC (Mel-frequency cepstral coefficients)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=config.N_MFCC, hop_length=config.HOP_LENGTH)
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)
        features.extend(mfcc_mean)
        features.extend(mfcc_std)
        
        # 2. Chroma features
        chroma = librosa.feature.chroma_stft(y=audio, sr=sr, hop_length=config.HOP_LENGTH)
        chroma_mean = np.mean(chroma, axis=1)
        chroma_std = np.std(chroma, axis=1)
        features.extend(chroma_mean)
        features.extend(chroma_std)
        
        # 3. Mel-spectrogram
        mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=config.N_MELS, hop_length=config.HOP_LENGTH)
        mel_mean = np.mean(mel, axis=1)
        mel_std = np.std(mel, axis=1)
        features.extend(mel_mean)
        features.extend(mel_std)
        
        # 4. Spectral contrast
        contrast = librosa.feature.spectral_contrast(y=audio, sr=sr, hop_length=config.HOP_LENGTH)
        contrast_mean = np.mean(contrast, axis=1)
        contrast_std = np.std(contrast, axis=1)
        features.extend(contrast_mean)
        features.extend(contrast_std)
        
        # 5. Tonnetz (tonal centroid features)
        tonnetz = librosa.feature.tonnetz(y=audio, sr=sr, hop_length=config.HOP_LENGTH)
        tonnetz_mean = np.mean(tonnetz, axis=1)
        tonnetz_std = np.std(tonnetz, axis=1)
        features.extend(tonnetz_mean)
        features.extend(tonnetz_std)
        
        # 6. Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(y=audio, hop_length=config.HOP_LENGTH)
        zcr_mean = np.mean(zcr)
        zcr_std = np.std(zcr)
        features.extend([zcr_mean, zcr_std])
        
        # 7. RMS Energy
        rms = librosa.feature.rms(y=audio, hop_length=config.HOP_LENGTH)
        rms_mean = np.mean(rms)
        rms_std = np.std(rms)
        features.extend([rms_mean, rms_std])
        
        # 8. Pitch (fundamental frequency)
        pitches, magnitudes = librosa.piptrack(y=audio, sr=sr, hop_length=config.HOP_LENGTH)
        pitch_mean = np.mean(pitches[pitches > 0]) if np.any(pitches > 0) else 0
        pitch_std = np.std(pitches[pitches > 0]) if np.any(pitches > 0) else 0
        features.extend([pitch_mean, pitch_std])
        
        return np.array(features)
    
    except Exception as e:
        print(f"Error processing {file_path}: {str(e)}")
        return None


def get_emotion_from_filename(filename, dataset_type='ravdess'):
    """
    Extract emotion label from filename based on dataset naming convention
    
    Args:
        filename: Name of the audio file
        dataset_type: Type of dataset (ravdess, tess, savee, etc.)
    
    Returns:
        Emotion label
    """
    if dataset_type == 'ravdess':
        # RAVDESS format: 03-01-01-01-01-01-01.wav
        # 3rd digit is emotion: 01=neutral, 02=calm, 03=happy, 04=sad, 05=angry, 06=fearful, 07=disgust, 08=surprised
        parts = filename.split('-')
        if len(parts) >= 3:
            emotion_code = int(parts[2])
            emotion_map = {1: 'neutral', 2: 'neutral', 3: 'happy', 4: 'sad', 
                         5: 'angry', 6: 'fear', 7: 'disgust', 8: 'surprise'}
            return emotion_map.get(emotion_code, 'neutral')
    
    elif dataset_type == 'tess':
        # TESS format: OAF_back_angry.wav
        filename_lower = filename.lower()
        for emotion in config.EMOTION_LABELS:
            if emotion in filename_lower:
                return emotion
    
    elif dataset_type == 'savee':
        # SAVEE format: DC_a01.wav (first letter after _ indicates emotion)
        # a=anger, d=disgust, f=fear, h=happiness, n=neutral, sa=sadness, su=surprise
        filename_lower = filename.lower()
        if '_a' in filename_lower:
            return 'angry'
        elif '_d' in filename_lower:
            return 'disgust'
        elif '_f' in filename_lower:
            return 'fear'
        elif '_h' in filename_lower:
            return 'happy'
        elif '_n' in filename_lower:
            return 'neutral'
        elif '_sa' in filename_lower:
            return 'sad'
        elif '_su' in filename_lower:
            return 'surprise'
    
    # Default: check if emotion name is in filename
    filename_lower = filename.lower()
    for emotion in config.EMOTION_LABELS:
        if emotion in filename_lower:
            return emotion
    
    return None


def process_dataset(data_path=config.DATA_PATH, dataset_type='ravdess'):
    """
    Process all audio files in the dataset folder
    
    Args:
        data_path: Path to dataset folder
        dataset_type: Type of dataset for proper label extraction
    
    Returns:
        X (features), y (labels), feature names
    """
    print(f"Processing audio files from {data_path}...")
    
    X = []
    y = []
    filenames = []
    
    # Walk through all subdirectories
    audio_files = []
    for root, dirs, files in os.walk(data_path):
        for file in files:
            if file.endswith(('.wav', '.mp3', '.flac', '.ogg')):
                audio_files.append(os.path.join(root, file))
    
    print(f"Found {len(audio_files)} audio files")
    
    # Process each audio file
    for file_path in tqdm(audio_files, desc="Extracting features"):
        filename = os.path.basename(file_path)
        
        # Extract emotion label
        emotion = get_emotion_from_filename(filename, dataset_type)
        
        if emotion and emotion in config.EMOTIONS:
            # Extract features
            features = extract_features(file_path)
            
            if features is not None:
                X.append(features)
                y.append(config.EMOTIONS[emotion])
                filenames.append(filename)
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"\nProcessed {len(X)} audio files successfully")
    print(f"Feature vector shape: {X.shape}")
    print(f"Emotion distribution:")
    
    # Display emotion distribution
    for emotion, code in config.EMOTIONS.items():
        count = np.sum(y == code)
        print(f"  {emotion}: {count}")
    
    return X, y, filenames


def save_processed_data(X, y, filenames, output_path=config.PROCESSED_DATA_PATH):
    """
    Save processed features and labels
    """
    os.makedirs(output_path, exist_ok=True)
    
    # Save as pickle
    data = {
        'features': X,
        'labels': y,
        'filenames': filenames
    }
    
    with open(os.path.join(output_path, 'processed_data.pkl'), 'wb') as f:
        pickle.dump(data, f)
    
    # Also save as CSV for inspection
    df = pd.DataFrame(X)
    df['emotion'] = y
    df['filename'] = filenames
    df.to_csv(os.path.join(output_path, 'features.csv'), index=False)
    
    print(f"\nProcessed data saved to {output_path}")


def load_processed_data(input_path=config.PROCESSED_DATA_PATH):
    """
    Load processed features and labels
    """
    with open(os.path.join(input_path, 'processed_data.pkl'), 'rb') as f:
        data = pickle.load(f)
    
    return data['features'], data['labels'], data['filenames']


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Preprocess audio data for emotion recognition')
    parser.add_argument('--data_path', type=str, default=config.DATA_PATH,
                      help='Path to raw audio data')
    parser.add_argument('--dataset_type', type=str, default='ravdess',
                      choices=['ravdess', 'tess', 'savee', 'auto'],
                      help='Dataset type for label extraction')
    
    args = parser.parse_args()
    
    # Process dataset
    X, y, filenames = process_dataset(args.data_path, args.dataset_type)
    
    if len(X) > 0:
        # Save processed data
        save_processed_data(X, y, filenames)
        print("\nPreprocessing completed successfully!")
    else:
        print("\nNo audio files were processed. Please check your data path and dataset type.")

