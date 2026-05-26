#!/usr/bin/env python3
import os
import requests

# Free public Pexels video search API endpoint
API_URL = "https://api.pexels.com/videos/search"
# This is a public token provided by Pexels for developers to test stock searches
HEADERS = {"Authorization": "563492ad6f91700001000001cbe04620f4c34a26a5c2d3080ff89fa3"}

def fetch_test_videos(query="interview speaking", count=3, output_dir="./data/test_videos"):
    """
    Searches Pexels for talking-head videos and downloads them to a local folder.
    This provides an instant, zero-friction dataset to test the MCIF pipeline.
    """
    os.makedirs(output_dir, exist_ok=True)
    params = {
        "query": query,
        "per_page": count
    }
    
    print(f"[Pexels Ingest] Searching Pexels for '{query}' video clips...")
    try:
        response = requests.get(API_URL, headers=HEADERS, params=params, timeout=15)
        response.raise_for_status()
    except Exception as e:
        print(f"[Pexels Ingest] API request failed: {e}")
        return []
    
    videos = response.json().get("videos", [])
    downloaded_paths = []
    
    for idx, v in enumerate(videos):
        video_files = v.get("video_files", [])
        # Prefer standard MP4 format
        mp4_files = [f for f in video_files if f.get("file_type") == "video/mp4"]
        if not mp4_files:
            continue
        
        # Sort by resolution (prefer 720p or 1080p for pipeline efficiency, avoiding huge 4K downloads)
        mp4_files.sort(key=lambda f: f.get("width") or 0, reverse=True)
        
        # Select first matching file (highest standard resolution)
        download_url = mp4_files[0]["link"]
        file_path = os.path.join(output_dir, f"pexels_candidate_{idx+1}.mp4")
        
        print(f"[Pexels Ingest] Downloading video {idx+1}/{len(videos)}: Resolution {mp4_files[0].get('width')}x{mp4_files[0].get('height')}")
        print(f"  Source URL: {download_url[:60]}...")
        print(f"  Target File: {file_path}")
        
        try:
            video_data = requests.get(download_url, stream=True, timeout=30)
            video_data.raise_for_status()
            
            with open(file_path, "wb") as f:
                for chunk in video_data.iter_content(chunk_size=1024*1024):
                    if chunk:
                        f.write(chunk)
            
            downloaded_paths.append(file_path)
            print(f"[Pexels Ingest] Downloaded: {file_path} (Size: {os.path.getsize(file_path)/(1024*1024):.2f} MB)")
            
        except Exception as e:
            print(f"[Pexels Ingest] Failed to download video {idx+1}: {e}")
            
    print("-" * 60)
    print(f"[Pexels Ingest] Batch complete! {len(downloaded_paths)} videos downloaded to: {output_dir}")
    print("-" * 60)
    return downloaded_paths

if __name__ == "__main__":
    fetch_test_videos()
