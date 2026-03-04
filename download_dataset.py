"""
Helper script to download speech emotion datasets
"""

import os
import requests
from tqdm import tqdm
import zipfile


def download_file(url, destination):
    """
    Download file with progress bar
    """
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(destination, 'wb') as file, tqdm(
        desc=destination,
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as progress_bar:
        for data in response.iter_content(chunk_size=1024):
            size = file.write(data)
            progress_bar.update(size)


def extract_zip(zip_path, extract_to):
    """
    Extract zip file
    """
    print(f"\nExtracting {zip_path}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print("Extraction complete!")


def download_ravdess():
    """
    Instructions for downloading RAVDESS dataset
    (Cannot be directly downloaded via script - requires manual download)
    """
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║          RAVDESS Dataset Download Instructions               ║
    ╚══════════════════════════════════════════════════════════════╝
    
    The RAVDESS dataset is one of the best for speech emotion recognition.
    
    📥 DOWNLOAD STEPS:
    
    1. Visit: https://zenodo.org/record/1188976
    
    2. Download: "Audio_Speech_Actors_01-24.zip" (about 2.5 GB)
    
    3. Extract the zip file
    
    4. Copy all Actor folders to: data/raw/
    
    5. Your structure should look like:
       data/raw/
       ├── Actor_01/
       │   ├── 03-01-01-01-01-01-01.wav
       │   ├── 03-01-02-01-01-01-01.wav
       │   └── ...
       ├── Actor_02/
       └── ...
    
    6. Run preprocessing:
       python preprocessing.py --data_path data/raw --dataset_type ravdess
    
    ℹ️  DATASET INFO:
    - 24 professional actors (12 male, 12 female)
    - 1,440 audio files
    - 8 emotions: neutral, calm, happy, sad, angry, fearful, disgust, surprised
    - High quality recordings
    
    ✅ This is the RECOMMENDED dataset for this project!
    """)


def download_tess_instructions():
    """
    Instructions for downloading TESS dataset
    """
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║            TESS Dataset Download Instructions                ║
    ╚══════════════════════════════════════════════════════════════╝
    
    📥 DOWNLOAD STEPS:
    
    1. Create a Kaggle account (if you don't have one): https://www.kaggle.com
    
    2. Visit: https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess
    
    3. Click "Download" button (requires Kaggle login)
    
    4. Extract the downloaded zip file
    
    5. Copy all files to: data/raw/TESS/
    
    6. Run preprocessing:
       python preprocessing.py --data_path data/raw/TESS --dataset_type tess
    
    ℹ️  DATASET INFO:
    - 2 actresses (ages 26 and 64)
    - 2,800 audio files
    - 7 emotions: angry, disgust, fear, happy, pleasant surprise, sad, neutral
    - Good quality, English language
    """)


def download_sample_test_file():
    """
    Download a sample audio file for testing
    """
    print("\n📥 Downloading sample test audio file...")
    
    # Create test directory
    os.makedirs('test_samples', exist_ok=True)
    
    # Note: This is a placeholder. You would need actual sample URLs
    print("""
    ℹ️  To test the system, you can:
    
    1. Record your own voice saying emotional sentences
    
    2. Use online text-to-speech with different emotional tones
    
    3. Extract samples from the datasets after downloading
    
    4. Use any .wav or .mp3 file to test the prediction
    
    Example test command:
      python predict.py test_samples/your_audio.wav
    
    Or use the web interface:
      streamlit run app.py
    """)


def main():
    """
    Main function
    """
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║       Speech Emotion Recognition - Dataset Downloader       ║
    ╚══════════════════════════════════════════════════════════════╝
    
    This script helps you download datasets for training the model.
    
    Available datasets:
    
    1. RAVDESS (Recommended) - 2.5 GB, 1,440 files, 24 actors
    2. TESS - 500 MB, 2,800 files, 2 actresses
    3. Sample test files
    
    """)
    
    choice = input("Enter your choice (1/2/3) or 'q' to quit: ").strip()
    
    if choice == '1':
        download_ravdess()
    elif choice == '2':
        download_tess_instructions()
    elif choice == '3':
        download_sample_test_file()
    elif choice.lower() == 'q':
        print("Goodbye!")
    else:
        print("Invalid choice. Please run the script again.")
    
    print("\n" + "="*60)
    print("💡 TIP: After downloading and extracting your dataset,")
    print("   run: python preprocessing.py --data_path data/raw --dataset_type ravdess")
    print("="*60)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nDownload cancelled by user.")
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")

