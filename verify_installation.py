"""
Installation verification script
Checks if all dependencies are installed and project structure is correct
"""

import sys
import os

# Fix encoding for Windows
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')


def print_header(text):
    """Print formatted header"""
    print("\n" + "="*60)
    print(f"  {text}")
    print("="*60)


def check_python_version():
    """Check Python version"""
    print_header("Checking Python Version")
    version = sys.version_info
    print(f"Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major == 3 and version.minor >= 8:
        print("✅ Python version is compatible (3.8+)")
        return True
    else:
        print("❌ Python 3.8 or higher is required")
        return False


def check_dependencies():
    """Check if required packages are installed"""
    print_header("Checking Dependencies")
    
    required_packages = [
        'streamlit',
        'librosa',
        'soundfile',
        'numpy',
        'pandas',
        'sklearn',
        'tensorflow',
        'keras',
        'matplotlib',
        'seaborn',
        'scipy'
    ]
    
    missing = []
    installed = []
    
    for package in required_packages:
        try:
            if package == 'sklearn':
                __import__('sklearn')
            else:
                __import__(package)
            
            # Get version
            try:
                if package == 'sklearn':
                    import sklearn
                    version = sklearn.__version__
                else:
                    mod = __import__(package)
                    version = mod.__version__
                installed.append(f"✅ {package:15s} v{version}")
            except:
                installed.append(f"✅ {package:15s} (installed)")
        except ImportError:
            missing.append(f"❌ {package:15s} (missing)")
    
    # Print results
    for pkg in installed:
        print(pkg)
    
    for pkg in missing:
        print(pkg)
    
    if missing:
        print("\n⚠️  Missing packages detected!")
        print("Install them with: pip install -r requirements.txt")
        return False
    else:
        print("\n✅ All dependencies are installed!")
        return True


def check_project_structure():
    """Check if project directories exist"""
    print_header("Checking Project Structure")
    
    required_dirs = [
        'data',
        'data/raw',
        'data/processed',
        'models',
        'logs'
    ]
    
    required_files = [
        'config.py',
        'preprocessing.py',
        'train.py',
        'predict.py',
        'app.py',
        'main.py',
        'requirements.txt',
        'README.md'
    ]
    
    all_good = True
    
    # Check directories
    print("\nDirectories:")
    for directory in required_dirs:
        if os.path.exists(directory):
            print(f"✅ {directory}/")
        else:
            print(f"❌ {directory}/ (missing)")
            all_good = False
    
    # Check files
    print("\nCore Files:")
    for file in required_files:
        if os.path.exists(file):
            size = os.path.getsize(file)
            print(f"✅ {file:25s} ({size:,} bytes)")
        else:
            print(f"❌ {file:25s} (missing)")
            all_good = False
    
    if all_good:
        print("\n✅ Project structure is complete!")
    else:
        print("\n⚠️  Some files or directories are missing!")
    
    return all_good


def check_dataset():
    """Check if dataset exists"""
    print_header("Checking Dataset")
    
    data_path = 'data/raw'
    
    if not os.path.exists(data_path):
        print(f"❌ Data directory not found: {data_path}")
        return False
    
    # Count audio files
    audio_extensions = ('.wav', '.mp3', '.flac', '.ogg', '.m4a')
    audio_files = []
    
    for root, dirs, files in os.walk(data_path):
        for file in files:
            if file.lower().endswith(audio_extensions):
                audio_files.append(os.path.join(root, file))
    
    if len(audio_files) == 0:
        print(f"⚠️  No audio files found in {data_path}")
        print("\n📥 You need to download a dataset:")
        print("   1. Run: python download_dataset.py")
        print("   2. Or manually download RAVDESS from:")
        print("      https://zenodo.org/record/1188976")
        print("   3. Extract to data/raw/")
        return False
    else:
        print(f"✅ Found {len(audio_files)} audio files")
        
        # Show sample files
        print("\nSample files:")
        for i, file in enumerate(audio_files[:5], 1):
            filename = os.path.basename(file)
            size = os.path.getsize(file) / 1024  # KB
            print(f"   {i}. {filename} ({size:.1f} KB)")
        
        if len(audio_files) > 5:
            print(f"   ... and {len(audio_files) - 5} more files")
        
        return True


def check_processed_data():
    """Check if preprocessed data exists"""
    print_header("Checking Preprocessed Data")
    
    processed_file = 'data/processed/processed_data.pkl'
    
    if os.path.exists(processed_file):
        size = os.path.getsize(processed_file) / (1024 * 1024)  # MB
        print(f"✅ Preprocessed data exists ({size:.2f} MB)")
        return True
    else:
        print("⚠️  Preprocessed data not found")
        print("\n📊 You need to preprocess the dataset:")
        print("   python main.py --mode preprocess --data_path data/raw --dataset_type ravdess")
        return False


def check_trained_model():
    """Check if trained model exists"""
    print_header("Checking Trained Model")
    
    model_file = 'models/best_model.h5'
    scaler_file = 'models/scaler.pkl'
    
    model_exists = os.path.exists(model_file)
    scaler_exists = os.path.exists(scaler_file)
    
    if model_exists and scaler_exists:
        model_size = os.path.getsize(model_file) / (1024 * 1024)  # MB
        print(f"✅ Trained model exists ({model_size:.2f} MB)")
        print(f"✅ Scaler exists")
        
        # Check model info
        try:
            import pickle
            info_path = 'models/model_info.pkl'
            if os.path.exists(info_path):
                with open(info_path, 'rb') as f:
                    info = pickle.load(f)
                print(f"\nModel Information:")
                print(f"   Accuracy: {info.get('test_accuracy', 0)*100:.2f}%")
                print(f"   Features: {info.get('input_shape', 'N/A')}")
                print(f"   Emotions: {', '.join(info.get('emotion_labels', []))}")
        except:
            pass
        
        return True
    else:
        if not model_exists:
            print("❌ Model file not found")
        if not scaler_exists:
            print("❌ Scaler file not found")
        
        print("\n🎯 You need to train the model:")
        print("   python main.py --mode train")
        return False


def print_next_steps(checks):
    """Print recommended next steps based on checks"""
    print_header("Recommended Next Steps")
    
    if not checks['dependencies']:
        print("1️⃣  Install dependencies:")
        print("   pip install -r requirements.txt\n")
    
    if not checks['dataset']:
        print("2️⃣  Download dataset:")
        print("   python download_dataset.py")
        print("   Or visit: https://zenodo.org/record/1188976\n")
    
    if checks['dataset'] and not checks['processed']:
        print("3️⃣  Preprocess data:")
        print("   python main.py --mode preprocess --data_path data/raw --dataset_type ravdess\n")
    
    if checks['processed'] and not checks['model']:
        print("4️⃣  Train model:")
        print("   python main.py --mode train\n")
    
    if checks['model']:
        print("✅ Everything is ready!")
        print("\n🚀 Launch the application:")
        print("   python main.py --mode app")
        print("   or")
        print("   streamlit run app.py")
        print("\n💡 Or test with a single file:")
        print("   python main.py --mode predict --audio_path your_audio.wav")
    
    print("\n📖 For more information, see:")
    print("   - README.md (full documentation)")
    print("   - QUICK_START.md (quick setup guide)")
    print("   - USAGE_EXAMPLES.md (usage examples)")


def main():
    """Main verification function"""
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║                                                          ║
    ║   🎙️  Speech Emotion Recognition - Installation Check   ║
    ║                                                          ║
    ╚══════════════════════════════════════════════════════════╝
    """)
    
    checks = {
        'python': check_python_version(),
        'dependencies': False,
        'structure': False,
        'dataset': False,
        'processed': False,
        'model': False
    }
    
    if checks['python']:
        checks['dependencies'] = check_dependencies()
    
    checks['structure'] = check_project_structure()
    checks['dataset'] = check_dataset()
    
    if checks['dataset']:
        checks['processed'] = check_processed_data()
    
    if checks['processed']:
        checks['model'] = check_trained_model()
    
    # Print summary
    print_header("Summary")
    
    status_items = [
        ("Python Version", checks['python']),
        ("Dependencies", checks['dependencies']),
        ("Project Structure", checks['structure']),
        ("Dataset", checks['dataset']),
        ("Preprocessed Data", checks['processed']),
        ("Trained Model", checks['model'])
    ]
    
    for item, status in status_items:
        symbol = "✅" if status else "❌"
        print(f"{symbol} {item}")
    
    # Calculate completion
    completion = sum(checks.values()) / len(checks) * 100
    print(f"\n📊 Project Setup: {completion:.0f}% Complete")
    
    # Next steps
    print_next_steps(checks)
    
    print("\n" + "="*60)
    print("Verification complete!")
    print("="*60 + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nVerification cancelled by user.")
    except Exception as e:
        print(f"\n❌ Error during verification: {str(e)}")
        import traceback
        traceback.print_exc()

