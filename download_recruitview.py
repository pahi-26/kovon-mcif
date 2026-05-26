#!/usr/bin/env python3
import os
import sys
from huggingface_hub import snapshot_download

def download_dataset(hf_token: str = None, output_dir: str = "./data/recruitview"):
    """
    Downloads the RecruitView dataset securely from Hugging Face.
    Ensure your academic request has been approved at:
    https://huggingface.co/datasets/AI4A-lab/RecruitView
    """
    token = hf_token or os.environ.get("HF_TOKEN", "")
    
    if not token:
        print("[RecruitView Ingest] Error: No Hugging Face token provided.")
        print("Please pass your token as an argument or set the 'HF_TOKEN' environment variable.")
        print("Generate a token in your Hugging Face settings -> Access Tokens.")
        sys.exit(1)

    print(f"[RecruitView Ingest] Initializing download from AI4A-lab/RecruitView...")
    print(f"  Target Directory: {output_dir}")
    
    try:
        # Download the dataset using Hugging Face snapshot downloader
        local_path = snapshot_download(
            repo_id="AI4A-lab/RecruitView",
            repo_type="dataset",
            token=token,
            local_dir=output_dir,
            ignore_patterns=[".git*", "*.csv.md5"] # Ignore Git metadata to optimize space
        )
        print("-" * 65)
        print(f"[RecruitView Ingest] Download complete! Assets stored at: {local_path}")
        print("You can now run 'run_pipeline.py' pointing to any of these downloaded clips.")
        print("-" * 65)
        
    except Exception as e:
        print(f"[RecruitView Ingest] Download failed: {e}")
        print("Verify that your academic access request has been approved on Hugging Face.")
        sys.exit(1)

if __name__ == "__main__":
    # If a token is passed in CLI arguments, use it
    token_arg = sys.argv[1] if len(sys.argv) > 1 else None
    download_dataset(token_arg)
