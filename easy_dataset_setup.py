"""
Easy Dataset Setup Helper
Helps you download and extract the RAVDESS dataset with minimal steps
"""

import os
import sys
import zipfile
import webbrowser
from pathlib import Path


def print_header(text):
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70)


def open_download_page():
    """Open the RAVDESS download page in browser"""
    url = "https://zenodo.org/record/1188976"
    print(f"\n📥 Opening download page in your browser...")
    print(f"   URL: {url}")
    
    try:
        webbrowser.open(url)
        print("✅ Browser opened successfully!")
        return True
    except Exception as e:
        print(f"❌ Could not open browser: {e}")
        print(f"   Please manually visit: {url}")
        return False


def find_zip_file():
    """Look for RAVDESS zip file in common download locations"""
    print("\n🔍 Looking for RAVDESS zip file...")
    
    # Common download locations
    search_paths = [
        Path.home() / "Downloads",
        Path.home() / "Desktop",
        Path("."),  # Current directory
    ]
    
    found_files = []
    
    for path in search_paths:
        if path.exists():
            for file in path.glob("*Audio*Speech*Actors*.zip"):
                found_files.append(file)
            for file in path.glob("*RAVDESS*.zip"):
                found_files.append(file)
    
    if found_files:
        print(f"\n✅ Found {len(found_files)} potential RAVDESS file(s):")
        for i, file in enumerate(found_files, 1):
            size_mb = file.stat().st_size / (1024 * 1024)
            print(f"   {i}. {file.name} ({size_mb:.1f} MB)")
            print(f"      Location: {file.parent}")
        return found_files
    else:
        print("❌ No RAVDESS zip file found in common locations")
        print("   Please download it first from the browser")
        return []


def extract_dataset(zip_path, extract_to="data/raw"):
    """Extract the dataset to the target folder"""
    print(f"\n📦 Extracting dataset...")
    print(f"   From: {zip_path}")
    print(f"   To: {extract_to}")
    
    try:
        os.makedirs(extract_to, exist_ok=True)
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            # Get list of files
            file_list = zip_ref.namelist()
            total_files = len(file_list)
            
            print(f"\n   Extracting {total_files} files...")
            
            # Extract with progress
            for i, file in enumerate(file_list, 1):
                zip_ref.extract(file, extract_to)
                if i % 100 == 0 or i == total_files:
                    print(f"   Progress: {i}/{total_files} files ({i*100//total_files}%)")
        
        print(f"\n✅ Extraction complete!")
        return True
        
    except Exception as e:
        print(f"\n❌ Error extracting file: {e}")
        return False


def verify_structure():
    """Verify the extracted dataset structure"""
    print("\n🔍 Verifying dataset structure...")
    
    data_path = Path("data/raw")
    
    if not data_path.exists():
        print("❌ data/raw/ directory not found")
        return False
    
    # Look for Actor folders
    actor_folders = list(data_path.glob("Actor_*"))
    
    if not actor_folders:
        # Maybe files are in a subdirectory
        audio_folders = list(data_path.glob("**/Actor_*"))
        if audio_folders:
            print(f"\n⚠️  Found Actor folders in subdirectory")
            print(f"   Moving them to data/raw/...")
            
            for folder in audio_folders:
                import shutil
                dest = data_path / folder.name
                if not dest.exists():
                    shutil.move(str(folder), str(dest))
                    print(f"   Moved: {folder.name}")
            
            actor_folders = list(data_path.glob("Actor_*"))
    
    if actor_folders:
        print(f"\n✅ Found {len(actor_folders)} Actor folders")
        
        # Count audio files
        total_audio = 0
        for folder in actor_folders[:3]:  # Check first 3
            audio_files = list(folder.glob("*.wav"))
            total_audio += len(audio_files)
            print(f"   {folder.name}: {len(audio_files)} files")
        
        if len(actor_folders) > 3:
            print(f"   ... and {len(actor_folders) - 3} more folders")
        
        return True
    else:
        print("❌ No Actor folders found")
        return False


def main():
    """Main setup function"""
    print("""
    ╔══════════════════════════════════════════════════════════════════╗
    ║                                                                  ║
    ║         🎙️  Easy RAVDESS Dataset Setup Assistant 🎙️            ║
    ║                                                                  ║
    ╚══════════════════════════════════════════════════════════════════╝
    
    This script will help you download and set up the RAVDESS dataset
    in just a few easy steps!
    """)
    
    print_header("STEP 1: Download the Dataset")
    
    print("""
    Option 1: Download manually (RECOMMENDED)
    ==========================================
    1. I'll open the download page in your browser
    2. Click the green "Download" button next to "Audio_Speech_Actors_01-24.zip"
    3. Wait for download to complete (2.5 GB)
    4. Come back here when done!
    
    Option 2: Already downloaded?
    =============================
    If you already have the file, just tell me!
    """)
    
    choice = input("\nChoose an option:\n  1 - Open download page\n  2 - I already downloaded it\n  3 - Exit\n\nYour choice (1/2/3): ").strip()
    
    if choice == '1':
        open_download_page()
        input("\n⏸️  Press ENTER when the download is complete...")
    elif choice == '2':
        print("\n✅ Great! Let's find the file...")
    elif choice == '3':
        print("\n👋 Goodbye!")
        return
    else:
        print("\n❌ Invalid choice. Exiting.")
        return
    
    print_header("STEP 2: Locate the Downloaded File")
    
    found_files = find_zip_file()
    
    if found_files:
        if len(found_files) == 1:
            zip_file = found_files[0]
            print(f"\n✅ Using: {zip_file.name}")
        else:
            print("\nWhich file should I use?")
            for i, file in enumerate(found_files, 1):
                print(f"  {i}. {file.name}")
            
            while True:
                try:
                    idx = int(input("\nEnter number (1-{}): ".format(len(found_files))).strip())
                    if 1 <= idx <= len(found_files):
                        zip_file = found_files[idx - 1]
                        break
                    else:
                        print("Invalid number. Try again.")
                except ValueError:
                    print("Please enter a valid number.")
    else:
        print("\n💡 Manual path entry:")
        zip_path = input("Enter the full path to your RAVDESS zip file: ").strip()
        zip_file = Path(zip_path.strip('"').strip("'"))
        
        if not zip_file.exists():
            print(f"\n❌ File not found: {zip_file}")
            print("\nPlease make sure you've downloaded the file and try again.")
            return
    
    print_header("STEP 3: Extract Dataset")
    
    if extract_dataset(zip_file):
        print_header("STEP 4: Verify Structure")
        
        if verify_structure():
            print_header("🎉 SUCCESS!")
            print("""
    ✅ Dataset successfully downloaded and extracted!
    
    📁 Your data is ready in: data/raw/
    
    🚀 NEXT STEPS:
    
    1. Preprocess the data:
       python main.py --mode preprocess --data_path data/raw --dataset_type ravdess
    
    2. Train the model:
       python main.py --mode train
    
    3. Launch the app:
       python main.py --mode app
    
    Or run the verification:
       python verify_installation.py
    
    ═══════════════════════════════════════════════════════════════
    """)
        else:
            print("\n⚠️  Dataset structure verification failed.")
            print("   Please check data/raw/ folder manually.")
    else:
        print("\n❌ Extraction failed. Please try manually extracting the zip file.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Setup cancelled by user")
    except Exception as e:
        print(f"\n❌ An error occurred: {str(e)}")
        import traceback
        traceback.print_exc()

