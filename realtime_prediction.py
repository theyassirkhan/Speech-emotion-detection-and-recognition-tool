"""
Real-time Speech Emotion Recognition
Captures audio from microphone and predicts emotions in real-time
"""

import numpy as np
import sounddevice as sd
import librosa
import queue
import threading
import time
from predict import EmotionPredictor
import config


class RealtimeEmotionDetector:
    """
    Real-time emotion detector using microphone input
    """
    
    def __init__(self, model_path=None, scaler_path=None, chunk_duration=3.0):
        """
        Initialize real-time detector
        
        Args:
            model_path: Path to trained model
            scaler_path: Path to scaler
            chunk_duration: Duration of audio chunks to analyze (seconds)
        """
        print("Initializing real-time emotion detector...")
        
        # Load predictor
        self.predictor = EmotionPredictor(model_path, scaler_path)
        
        # Audio parameters
        self.sample_rate = config.SAMPLE_RATE
        self.chunk_duration = chunk_duration
        self.chunk_samples = int(self.sample_rate * chunk_duration)
        
        # Audio buffer
        self.audio_queue = queue.Queue()
        self.is_recording = False
        self.recording_thread = None
        
        # Latest prediction
        self.latest_prediction = None
        self.prediction_lock = threading.Lock()
        
        print("✅ Real-time detector ready!")
    
    def audio_callback(self, indata, frames, time_info, status):
        """Callback function for audio stream"""
        if status:
            print(f"Audio status: {status}")
        
        # Add audio data to queue
        self.audio_queue.put(indata.copy())
    
    def process_audio_chunk(self, audio_data):
        """
        Process audio chunk and predict emotion
        
        Args:
            audio_data: Audio data array
        
        Returns:
            Prediction result
        """
        try:
            # Convert to mono if stereo
            if len(audio_data.shape) > 1:
                audio_data = np.mean(audio_data, axis=1)
            
            # Flatten and normalize
            audio_data = audio_data.flatten()
            audio_data = audio_data / (np.max(np.abs(audio_data)) + 1e-8)
            
            # Ensure correct length
            if len(audio_data) > self.chunk_samples:
                audio_data = audio_data[:self.chunk_samples]
            elif len(audio_data) < self.chunk_samples:
                audio_data = np.pad(audio_data, (0, self.chunk_samples - len(audio_data)))
            
            # Save temporarily for prediction
            import tempfile
            import soundfile as sf
            
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                sf.write(tmp.name, audio_data, self.sample_rate)
                tmp_path = tmp.name
            
            # Predict
            result = self.predictor.predict(tmp_path)
            
            # Clean up
            import os
            os.unlink(tmp_path)
            
            return result
            
        except Exception as e:
            print(f"Error processing audio: {e}")
            return {'error': str(e)}
    
    def processing_loop(self):
        """Continuous audio processing loop"""
        print("\n🎙️  Recording... Speak into your microphone!")
        print("Press Ctrl+C to stop\n")
        
        buffer = []
        
        while self.is_recording:
            try:
                # Get audio data from queue (with timeout)
                data = self.audio_queue.get(timeout=0.1)
                buffer.append(data)
                
                # Calculate current buffer length
                buffer_samples = sum(len(chunk) for chunk in buffer)
                
                # When we have enough data for one chunk
                if buffer_samples >= self.chunk_samples:
                    # Concatenate buffer
                    audio_chunk = np.concatenate(buffer)
                    
                    # Process chunk
                    result = self.process_audio_chunk(audio_chunk)
                    
                    # Update latest prediction
                    with self.prediction_lock:
                        self.latest_prediction = result
                    
                    # Display result
                    if 'error' not in result:
                        emotion = result['emotion']
                        confidence = result['confidence'] * 100
                        
                        # Emoji mapping
                        emoji_map = {
                            'angry': '😠',
                            'disgust': '🤢',
                            'fear': '😨',
                            'happy': '😊',
                            'neutral': '😐',
                            'sad': '😢',
                            'surprise': '😲'
                        }
                        
                        emoji = emoji_map.get(emotion, '🎭')
                        
                        print(f"\r{emoji} {emotion.upper():10s} | Confidence: {confidence:5.1f}% | " + 
                              f"Time: {time.strftime('%H:%M:%S')}", end='', flush=True)
                    
                    # Clear buffer (keep small overlap for continuity)
                    overlap_samples = int(self.sample_rate * 0.5)  # 0.5 second overlap
                    buffer = [audio_chunk[-overlap_samples:]]
            
            except queue.Empty:
                continue
            except Exception as e:
                print(f"\nError in processing loop: {e}")
                continue
    
    def start_recording(self, duration=None):
        """
        Start recording and processing audio
        
        Args:
            duration: Recording duration in seconds (None for continuous)
        """
        if self.is_recording:
            print("Already recording!")
            return
        
        self.is_recording = True
        
        # Start processing thread
        self.recording_thread = threading.Thread(target=self.processing_loop)
        self.recording_thread.start()
        
        # Start audio stream
        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                callback=self.audio_callback,
                blocksize=int(self.sample_rate * 0.1)  # 100ms blocks
            ):
                if duration:
                    time.sleep(duration)
                    self.stop_recording()
                else:
                    # Run until interrupted
                    try:
                        while self.is_recording:
                            time.sleep(0.1)
                    except KeyboardInterrupt:
                        print("\n\n⏸️  Stopping...")
                        self.stop_recording()
        
        except Exception as e:
            print(f"\n❌ Error with audio stream: {e}")
            self.stop_recording()
    
    def stop_recording(self):
        """Stop recording"""
        self.is_recording = False
        
        if self.recording_thread:
            self.recording_thread.join(timeout=2)
        
        print("\n✅ Recording stopped")
    
    def get_latest_prediction(self):
        """Get the latest emotion prediction"""
        with self.prediction_lock:
            return self.latest_prediction


def record_audio(duration=3, sample_rate=22050):
    """
    Record audio from microphone
    
    Args:
        duration: Recording duration in seconds
        sample_rate: Sample rate
    
    Returns:
        Audio data array
    """
    print(f"\n🎙️  Recording for {duration} seconds...")
    print("Speak now!")
    
    # Record audio
    audio = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype='float32'
    )
    
    sd.wait()  # Wait for recording to complete
    
    print("✅ Recording complete!")
    
    return audio.flatten(), sample_rate


def save_recording(audio, sample_rate, filename='recorded_audio.wav'):
    """
    Save recorded audio to file
    
    Args:
        audio: Audio data
        sample_rate: Sample rate
        filename: Output filename
    """
    import soundfile as sf
    sf.write(filename, audio, sample_rate)
    print(f"✅ Audio saved to: {filename}")


def main():
    """Main function for CLI usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Real-time Speech Emotion Recognition')
    parser.add_argument(
        '--mode',
        type=str,
        choices=['realtime', 'record'],
        default='realtime',
        help='Mode: realtime (continuous) or record (single recording)'
    )
    parser.add_argument(
        '--duration',
        type=float,
        default=3.0,
        help='Duration for single recording (seconds)'
    )
    parser.add_argument(
        '--chunk-duration',
        type=float,
        default=3.0,
        help='Chunk duration for real-time analysis (seconds)'
    )
    parser.add_argument(
        '--save',
        type=str,
        default=None,
        help='Save recording to file (record mode only)'
    )
    
    args = parser.parse_args()
    
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║                                                          ║
    ║      🎙️  REAL-TIME EMOTION RECOGNITION 🎙️              ║
    ║                                                          ║
    ║  Speak into your microphone to detect emotions!         ║
    ║                                                          ║
    ╚══════════════════════════════════════════════════════════╝
    """)
    
    if args.mode == 'realtime':
        # Real-time continuous mode
        detector = RealtimeEmotionDetector(chunk_duration=args.chunk_duration)
        
        print("🎙️  REAL-TIME MODE")
        print("="*60)
        print("Emotions will be detected continuously as you speak.")
        print("Press Ctrl+C to stop.")
        print("="*60)
        
        try:
            detector.start_recording()
        except KeyboardInterrupt:
            print("\n\nStopping...")
            detector.stop_recording()
    
    elif args.mode == 'record':
        # Single recording mode
        print("🎙️  RECORD MODE")
        print("="*60)
        print(f"Recording a {args.duration}-second clip for analysis...")
        print("="*60)
        
        # Record audio
        audio, sr = record_audio(duration=args.duration, sample_rate=config.SAMPLE_RATE)
        
        # Save if requested
        if args.save:
            save_recording(audio, sr, args.save)
        else:
            # Save to temp file for prediction
            import tempfile
            import soundfile as sf
            
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                sf.write(tmp.name, audio, sr)
                tmp_path = tmp.name
        
        # Predict
        print("\n🔍 Analyzing emotion...")
        predictor = EmotionPredictor()
        result = predictor.predict(tmp_path if not args.save else args.save)
        
        # Display results
        print("\n" + "="*60)
        print("EMOTION PREDICTION RESULT")
        print("="*60)
        
        if 'error' in result:
            print(f"❌ Error: {result['error']}")
        else:
            emotion = result['emotion']
            confidence = result['confidence']
            
            emoji_map = {
                'angry': '😠',
                'disgust': '🤢',
                'fear': '😨',
                'happy': '😊',
                'neutral': '😐',
                'sad': '😢',
                'surprise': '😲'
            }
            
            emoji = emoji_map.get(emotion, '🎭')
            
            print(f"\n{emoji} Detected Emotion: {emotion.upper()}")
            print(f"📊 Confidence: {confidence*100:.2f}%")
            
            print("\n🏆 Top 3 Predictions:")
            for i, (emo, prob) in enumerate(result['top_3'], 1):
                bar = '█' * int(prob * 40)
                print(f"  {i}. {emo.capitalize():12s} {bar} {prob*100:.2f}%")
        
        print("\n" + "="*60)
        
        # Clean up temp file
        if not args.save:
            import os
            os.unlink(tmp_path)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

