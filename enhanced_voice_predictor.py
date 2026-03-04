"""
Enhanced Voice Training Model
Combines PITCH analysis + WORD detection + VOICE characteristics
Provides comprehensive emotion detection based on HOW you speak AND WHAT you say
"""

import os
import numpy as np
import librosa
import speech_recognition as sr
import soundfile as sf
import tempfile
from predict import EmotionPredictor
from multimodal_prediction import MultimodalEmotionPredictor
import config


class EnhancedVoicePredictor:
    """
    Enhanced voice emotion predictor that analyzes:
    1. PITCH patterns (high/low, variations)
    2. WORDS spoken (emotion keywords)
    3. VOICE characteristics (speed, energy, tone)
    """
    
    def __init__(self):
        """Initialize all predictors and analyzers"""
        print("🎯 Initializing Enhanced Voice Training Model...")
        
        # Load audio-based predictor
        self.audio_predictor = EmotionPredictor(use_improved=True)
        
        # Load multimodal predictor for text analysis
        self.multimodal_predictor = MultimodalEmotionPredictor(use_transformers=False)
        
        # Speech recognizer
        self.recognizer = sr.Recognizer()
        
        print("✅ Enhanced Voice Model Ready!")
    
    def analyze_pitch_patterns(self, audio_path):
        """
        Analyze pitch patterns to detect emotion from voice tone
        
        Different emotions have different pitch characteristics:
        - ANGRY: High pitch, large variations, fast changes
        - HAPPY: Medium-high pitch, moderate variations
        - SAD: Low pitch, small variations, slow changes
        - FEAR: High pitch, rapid variations
        - NEUTRAL: Medium pitch, minimal variations
        - SURPRISE: Sudden pitch jumps
        - DISGUST: Low-medium pitch with specific patterns
        
        Args:
            audio_path: Path to audio file
        
        Returns:
            Dictionary with pitch analysis results
        """
        try:
            # Load audio
            audio, sr = librosa.load(audio_path, sr=config.SAMPLE_RATE, duration=config.DURATION)
            
            # Extract pitch using multiple methods for accuracy
            pitches, magnitudes = librosa.piptrack(y=audio, sr=sr, hop_length=config.HOP_LENGTH)
            
            # Get valid pitches (non-zero)
            valid_pitches = pitches[pitches > 0]
            
            if len(valid_pitches) == 0:
                print("⚠️  No pitch detected (silence or noise)")
                return None
            
            # Calculate pitch statistics
            pitch_mean = np.mean(valid_pitches)
            pitch_std = np.std(valid_pitches)
            pitch_min = np.min(valid_pitches)
            pitch_max = np.max(valid_pitches)
            pitch_range = pitch_max - pitch_min
            
            # Calculate pitch variation rate (how quickly pitch changes)
            pitch_diff = np.diff(valid_pitches)
            pitch_variation_rate = np.mean(np.abs(pitch_diff))
            
            # Detect pitch jumps (sudden changes - indicates surprise/fear)
            pitch_jumps = np.sum(np.abs(pitch_diff) > 50)  # Count large jumps
            
            # Classify pitch level
            if pitch_mean > 250:
                pitch_level = "high"
            elif pitch_mean > 150:
                pitch_level = "medium"
            else:
                pitch_level = "low"
            
            # Classify pitch variation
            if pitch_std > 50:
                pitch_variation = "high"
            elif pitch_std > 25:
                pitch_variation = "medium"
            else:
                pitch_variation = "low"
            
            # Emotion indicators based on pitch
            emotion_indicators = {}
            
            # ANGRY: High pitch + high variation + fast changes
            if pitch_mean > 200 and pitch_std > 40:
                emotion_indicators['angry'] = 0.8
            
            # HAPPY: Medium-high pitch + moderate variation
            if 180 < pitch_mean < 250 and 20 < pitch_std < 50:
                emotion_indicators['happy'] = 0.7
            
            # SAD: Low pitch + low variation
            if pitch_mean < 160 and pitch_std < 30:
                emotion_indicators['sad'] = 0.7
            
            # FEAR: High pitch + rapid variations + jumps
            if pitch_mean > 220 and pitch_jumps > 5:
                emotion_indicators['fear'] = 0.75
            
            # NEUTRAL: Medium pitch + minimal variation
            if 140 < pitch_mean < 200 and pitch_std < 25:
                emotion_indicators['neutral'] = 0.6
            
            # SURPRISE: Sudden pitch jumps
            if pitch_jumps > 8:
                emotion_indicators['surprise'] = 0.8
            
            # DISGUST: Low-medium pitch with specific pattern
            if 130 < pitch_mean < 180 and 15 < pitch_std < 35:
                emotion_indicators['disgust'] = 0.6
            
            result = {
                'pitch_mean': float(pitch_mean),
                'pitch_std': float(pitch_std),
                'pitch_min': float(pitch_min),
                'pitch_max': float(pitch_max),
                'pitch_range': float(pitch_range),
                'pitch_level': pitch_level,
                'pitch_variation': pitch_variation,
                'pitch_variation_rate': float(pitch_variation_rate),
                'pitch_jumps': int(pitch_jumps),
                'emotion_indicators': emotion_indicators
            }
            
            print(f"  🎵 Pitch Analysis:")
            print(f"     Mean: {pitch_mean:.1f} Hz ({pitch_level})")
            print(f"     Variation: {pitch_std:.1f} Hz ({pitch_variation})")
            print(f"     Range: {pitch_range:.1f} Hz")
            print(f"     Jumps: {pitch_jumps}")
            
            return result
            
        except Exception as e:
            print(f"❌ Pitch analysis error: {e}")
            return None
    
    def analyze_voice_characteristics(self, audio_path):
        """
        Analyze voice characteristics beyond pitch
        
        Includes:
        - Speaking rate (fast/slow)
        - Energy/loudness
        - Voice quality (clear/rough)
        - Pauses and rhythm
        
        Args:
            audio_path: Path to audio file
        
        Returns:
            Dictionary with voice characteristics
        """
        try:
            # Load audio
            audio, sr = librosa.load(audio_path, sr=config.SAMPLE_RATE, duration=config.DURATION)
            
            # 1. Speaking rate (zero crossing rate indicates speech activity)
            zcr = librosa.feature.zero_crossing_rate(audio, hop_length=config.HOP_LENGTH)
            zcr_mean = np.mean(zcr)
            
            # 2. Energy/loudness (RMS)
            rms = librosa.feature.rms(audio, hop_length=config.HOP_LENGTH)
            rms_mean = np.mean(rms)
            rms_std = np.std(rms)
            
            # 3. Spectral centroid (voice brightness/quality)
            spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr, hop_length=config.HOP_LENGTH)
            centroid_mean = np.mean(spectral_centroid)
            
            # 4. Tempo (speaking speed)
            onset_env = librosa.onset.onset_strength(y=audio, sr=sr)
            tempo = librosa.beat.tempo(onset_envelope=onset_env, sr=sr)[0]
            
            # Classify characteristics
            if rms_mean > 0.1:
                energy_level = "high"
            elif rms_mean > 0.05:
                energy_level = "medium"
            else:
                energy_level = "low"
            
            if tempo > 140:
                speaking_rate = "fast"
            elif tempo > 100:
                speaking_rate = "medium"
            else:
                speaking_rate = "slow"
            
            # Emotion indicators based on voice characteristics
            emotion_indicators = {}
            
            # ANGRY: High energy + fast rate
            if rms_mean > 0.08 and tempo > 130:
                emotion_indicators['angry'] = 0.7
            
            # HAPPY: Medium-high energy + moderate-fast rate
            if 0.06 < rms_mean < 0.12 and tempo > 110:
                emotion_indicators['happy'] = 0.6
            
            # SAD: Low energy + slow rate
            if rms_mean < 0.06 and tempo < 100:
                emotion_indicators['sad'] = 0.7
            
            # FEAR: High energy + fast rate + high variation
            if rms_mean > 0.08 and tempo > 130 and rms_std > 0.02:
                emotion_indicators['fear'] = 0.65
            
            # NEUTRAL: Medium energy + medium rate
            if 0.05 < rms_mean < 0.08 and 100 < tempo < 130:
                emotion_indicators['neutral'] = 0.5
            
            result = {
                'energy_level': energy_level,
                'energy_mean': float(rms_mean),
                'energy_variation': float(rms_std),
                'speaking_rate': speaking_rate,
                'tempo': float(tempo),
                'voice_brightness': float(centroid_mean),
                'zero_crossing_rate': float(zcr_mean),
                'emotion_indicators': emotion_indicators
            }
            
            print(f"  🎤 Voice Characteristics:")
            print(f"     Energy: {energy_level} ({rms_mean:.3f})")
            print(f"     Speaking Rate: {speaking_rate} ({tempo:.1f} BPM)")
            print(f"     Voice Brightness: {centroid_mean:.1f} Hz")
            
            return result
            
        except Exception as e:
            print(f"❌ Voice analysis error: {e}")
            return None
    
    def detect_words(self, audio_path):
        """
        Detect and analyze spoken words
        
        Args:
            audio_path: Path to audio file
        
        Returns:
            Dictionary with word analysis
        """
        try:
            print("  📝 Transcribing speech...")
            text = self.multimodal_predictor.transcribe_audio(audio_path)
            
            if text is None:
                print("  ⚠️  No words detected")
                return None
            
            # Analyze text emotion
            text_result = self.multimodal_predictor.analyze_text_emotion(text)
            
            return {
                'text': text,
                'word_count': len(text.split()),
                'emotion': text_result['emotion'],
                'confidence': text_result['confidence'],
                'probabilities': text_result['probabilities']
            }
            
        except Exception as e:
            print(f"❌ Word detection error: {e}")
            return None
    
    def combine_all_analyses(self, audio_result, pitch_result, voice_result, word_result):
        """
        Combine all analyses (audio features, pitch, voice, words) into final prediction
        
        Weighting:
        - Audio model: 30% (trained neural network)
        - Pitch patterns: 25% (how you speak)
        - Voice characteristics: 20% (energy, speed)
        - Word content: 25% (what you say)
        
        Args:
            audio_result: Result from audio model
            pitch_result: Pitch analysis result
            voice_result: Voice characteristics result
            word_result: Word detection result
        
        Returns:
            Combined prediction with detailed breakdown
        """
        from config import EMOTION_LABELS
        
        # Initialize combined scores
        combined_scores = {emotion: 0.0 for emotion in EMOTION_LABELS}
        
        # 1. Audio model (30% weight)
        audio_weight = 0.30
        for emotion in EMOTION_LABELS:
            combined_scores[emotion] += audio_result['probabilities'][emotion] * audio_weight
        
        # 2. Pitch patterns (25% weight)
        pitch_weight = 0.25
        if pitch_result and 'emotion_indicators' in pitch_result:
            for emotion, score in pitch_result['emotion_indicators'].items():
                combined_scores[emotion] += score * pitch_weight
        
        # 3. Voice characteristics (20% weight)
        voice_weight = 0.20
        if voice_result and 'emotion_indicators' in voice_result:
            for emotion, score in voice_result['emotion_indicators'].items():
                combined_scores[emotion] += score * voice_weight
        
        # 4. Word content (25% weight)
        word_weight = 0.25
        if word_result:
            for emotion in EMOTION_LABELS:
                combined_scores[emotion] += word_result['probabilities'][emotion] * word_weight
        
        # Normalize to probabilities
        total_score = sum(combined_scores.values())
        if total_score > 0:
            combined_probs = {k: v/total_score for k, v in combined_scores.items()}
        else:
            combined_probs = {k: 1/len(EMOTION_LABELS) for k in EMOTION_LABELS}
        
        # Get final prediction
        final_emotion = max(combined_probs, key=combined_probs.get)
        final_confidence = combined_probs[final_emotion]
        
        # Cap confidence at 99.98%
        if final_confidence >= 1.0:
            final_confidence = 0.9998
        
        # Sort probabilities
        sorted_probs = sorted(combined_probs.items(), key=lambda x: x[1], reverse=True)
        
        return {
            'emotion': final_emotion,
            'confidence': final_confidence,
            'probabilities': combined_probs,
            'top_3': sorted_probs[:3],
            'breakdown': {
                'audio_model': {
                    'emotion': audio_result['emotion'],
                    'confidence': audio_result['confidence'],
                    'weight': audio_weight
                },
                'pitch_analysis': {
                    'indicators': pitch_result['emotion_indicators'] if pitch_result else {},
                    'pitch_level': pitch_result['pitch_level'] if pitch_result else 'unknown',
                    'pitch_mean': pitch_result['pitch_mean'] if pitch_result else 0,
                    'weight': pitch_weight
                },
                'voice_characteristics': {
                    'indicators': voice_result['emotion_indicators'] if voice_result else {},
                    'energy_level': voice_result['energy_level'] if voice_result else 'unknown',
                    'speaking_rate': voice_result['speaking_rate'] if voice_result else 'unknown',
                    'weight': voice_weight
                },
                'word_content': {
                    'emotion': word_result['emotion'] if word_result else 'none',
                    'confidence': word_result['confidence'] if word_result else 0,
                    'text': word_result['text'] if word_result else '',
                    'weight': word_weight
                }
            }
        }
    
    def predict(self, audio_path):
        """
        Comprehensive emotion prediction using all analysis methods
        
        Args:
            audio_path: Path to audio file
        
        Returns:
            Complete prediction result with all analyses
        """
        print("\n" + "="*60)
        print("🎯 ENHANCED VOICE TRAINING MODEL - COMPREHENSIVE ANALYSIS")
        print("="*60)
        
        # 1. Audio model prediction (neural network)
        print("\n1️⃣  Running Audio Model (Neural Network)...")
        audio_result = self.audio_predictor.predict(audio_path)
        if 'error' in audio_result:
            return audio_result
        print(f"   ✅ Audio Model: {audio_result['emotion'].upper()} ({audio_result['confidence']*100:.1f}%)")
        
        # 2. Pitch pattern analysis
        print("\n2️⃣  Analyzing Pitch Patterns...")
        pitch_result = self.analyze_pitch_patterns(audio_path)
        if pitch_result and pitch_result['emotion_indicators']:
            top_pitch_emotion = max(pitch_result['emotion_indicators'], 
                                   key=pitch_result['emotion_indicators'].get)
            print(f"   ✅ Pitch suggests: {top_pitch_emotion.upper()}")
        
        # 3. Voice characteristics analysis
        print("\n3️⃣  Analyzing Voice Characteristics...")
        voice_result = self.analyze_voice_characteristics(audio_path)
        if voice_result and voice_result['emotion_indicators']:
            top_voice_emotion = max(voice_result['emotion_indicators'], 
                                   key=voice_result['emotion_indicators'].get)
            print(f"   ✅ Voice suggests: {top_voice_emotion.upper()}")
        
        # 4. Word detection and analysis
        print("\n4️⃣  Detecting and Analyzing Words...")
        word_result = self.detect_words(audio_path)
        if word_result:
            print(f"   ✅ Words suggest: {word_result['emotion'].upper()} ({word_result['confidence']*100:.1f}%)")
            print(f"   📝 Transcribed: \"{word_result['text']}\"")
        
        # 5. Combine all analyses
        print("\n5️⃣  Combining All Analyses...")
        final_result = self.combine_all_analyses(audio_result, pitch_result, voice_result, word_result)
        
        print("\n" + "="*60)
        print(f"🎯 FINAL PREDICTION: {final_result['emotion'].upper()}")
        print(f"   Confidence: {final_result['confidence']*100:.2f}%")
        print("="*60)
        
        return final_result


def predict_with_enhanced_model(audio_path):
    """
    Convenience function for enhanced prediction
    
    Args:
        audio_path: Path to audio file
    
    Returns:
        Enhanced prediction result
    """
    predictor = EnhancedVoicePredictor()
    return predictor.predict(audio_path)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Enhanced Voice Emotion Recognition')
    parser.add_argument('audio_path', type=str, help='Path to audio file')
    parser.add_argument('--show-details', action='store_true', help='Show detailed breakdown')
    
    args = parser.parse_args()
    
    # Create predictor
    predictor = EnhancedVoicePredictor()
    
    # Predict
    result = predictor.predict(args.audio_path)
    
    # Display results
    if 'error' not in result:
        print("\n📊 TOP 3 PREDICTIONS:")
        for i, (emotion, prob) in enumerate(result['top_3'], 1):
            print(f"   {i}. {emotion.upper()}: {prob*100:.2f}%")
        
        if args.show_details:
            print("\n🔍 DETAILED BREAKDOWN:")
            breakdown = result['breakdown']
            
            print(f"\n  🎵 Audio Model ({breakdown['audio_model']['weight']*100:.0f}% weight):")
            print(f"     Prediction: {breakdown['audio_model']['emotion'].upper()}")
            print(f"     Confidence: {breakdown['audio_model']['confidence']*100:.1f}%")
            
            print(f"\n  🎼 Pitch Analysis ({breakdown['pitch_analysis']['weight']*100:.0f}% weight):")
            print(f"     Pitch Level: {breakdown['pitch_analysis']['pitch_level']}")
            print(f"     Mean Pitch: {breakdown['pitch_analysis']['pitch_mean']:.1f} Hz")
            
            print(f"\n  🎤 Voice Characteristics ({breakdown['voice_characteristics']['weight']*100:.0f}% weight):")
            print(f"     Energy: {breakdown['voice_characteristics']['energy_level']}")
            print(f"     Speaking Rate: {breakdown['voice_characteristics']['speaking_rate']}")
            
            print(f"\n  📝 Word Content ({breakdown['word_content']['weight']*100:.0f}% weight):")
            if breakdown['word_content']['text']:
                print(f"     Text: \"{breakdown['word_content']['text']}\"")
                print(f"     Emotion: {breakdown['word_content']['emotion'].upper()}")
                print(f"     Confidence: {breakdown['word_content']['confidence']*100:.1f}%")
            else:
                print(f"     No words detected")
