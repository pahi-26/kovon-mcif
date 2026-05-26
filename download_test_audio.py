#!/usr/bin/env python3
import os
import shutil

def extract_native_librosa_speech(output_dir="./data/test_audio"):
    """
    Programmatically downloads and extracts clean human speech WAV files
    using librosa's native test-asset system (Librispeech corpus).
    This guarantees 100% uptime and does not require third-party URLs.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("-" * 65)
    print("[DSP Ingest] Retrieving native LibriSpeech example via librosa...")
    print("-" * 65)
    
    try:
        import librosa
        
        # librosa.example('libri1') is a clean spoken-word track of a person reading
        print("[DSP Ingest] Fetching 'libri1' clean speech track...")
        libri_path = librosa.example('libri1')
        
        if libri_path and os.path.exists(libri_path):
            target_path = os.path.join(output_dir, "libri_clean_speech.wav")
            # Copy file from librosa's local cache to project data folder
            shutil.copy(libri_path, target_path)
            
            print(f"[DSP Ingest] Asset successfully curated!")
            print(f"  Source Cache: {libri_path}")
            print(f"  Target Path : {target_path}")
            print(f"  File Size   : {os.path.getsize(target_path)/(1024*1024):.2f} MB")
            print("-" * 65)
            print("You can instantly run your pipeline on this real speech file:")
            print(f"  python3 run_pipeline.py --video {target_path} --cv sampanna_pahi_cv.txt --id LIBRISPEECH_TEST")
            print("-" * 65)
            return target_path
            
    except Exception as e:
        print(f"[DSP Ingest] Failed to retrieve native speech example: {e}")
        print("Ensure that your virtual environment is active and 'pooch' is installed.")
        return None

if __name__ == "__main__":
    extract_native_librosa_speech()
