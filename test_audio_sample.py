"""
Simple script to generate a test audio sample using text-to-speech
This can be used for testing the system if you don't have real audio files yet
"""

import numpy as np
import soundfile as sf


def generate_test_tone(filename='test_tone.wav', duration=3.0, frequency=440, sample_rate=22050):
    """
    Generate a simple test tone
    
    Args:
        filename: Output filename
        duration: Duration in seconds
        frequency: Frequency in Hz
        sample_rate: Sample rate
    """
    t = np.linspace(0, duration, int(sample_rate * duration))
    
    # Generate a simple tone with some modulation to simulate speech-like characteristics
    signal = 0.3 * np.sin(2 * np.pi * frequency * t)
    
    # Add some harmonics
    signal += 0.15 * np.sin(2 * np.pi * frequency * 2 * t)
    signal += 0.1 * np.sin(2 * np.pi * frequency * 3 * t)
    
    # Add amplitude modulation (simulate prosody)
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 2 * t)
    signal *= envelope
    
    # Save
    sf.write(filename, signal, sample_rate)
    print(f"✅ Test audio saved to: {filename}")
    print(f"   Duration: {duration}s")
    print(f"   Sample rate: {sample_rate} Hz")
    print(f"\n💡 You can test this file with:")
    print(f"   python predict.py {filename}")


def main():
    """Generate test audio samples"""
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║          Test Audio Sample Generator                    ║
    ╚══════════════════════════════════════════════════════════╝
    
    This script generates simple test audio tones.
    For real testing, you should:
    
    1. Record yourself speaking with emotion
    2. Download the RAVDESS dataset
    3. Use sample files from the dataset
    
    Generating test tone...
    """)
    
    import os
    os.makedirs('test_samples', exist_ok=True)
    
    # Generate different tones for testing
    generate_test_tone('test_samples/test_tone_low.wav', frequency=200)
    generate_test_tone('test_samples/test_tone_mid.wav', frequency=440)
    generate_test_tone('test_samples/test_tone_high.wav', frequency=880)
    
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║                  IMPORTANT NOTE                          ║
    ╚══════════════════════════════════════════════════════════╝
    
    ⚠️  These are just test tones, NOT real speech!
    
    The emotion recognition model is trained on SPEECH features,
    so these tones will give random/meaningless results.
    
    For real testing:
    
    📱 Option 1: Record yourself
       - Use your phone or computer microphone
       - Speak emotionally charged sentences
       - Save as WAV or MP3
    
    📥 Option 2: Use dataset samples
       - Download RAVDESS dataset
       - Use files from data/raw/ after extraction
    
    🌐 Option 3: Use the web app
       - Run: streamlit run app.py
       - Upload any audio file
       - See results with visualizations
    
    ══════════════════════════════════════════════════════════
    """)


if __name__ == "__main__":
    try:
        main()
    except ImportError as e:
        print(f"\n❌ Missing dependency: {e}")
        print("Install required packages: pip install soundfile numpy")
    except Exception as e:
        print(f"\n❌ Error: {e}")

