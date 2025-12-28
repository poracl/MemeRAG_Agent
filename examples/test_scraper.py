"""
Test script for meme scraper.

Usage:
    python examples/test_scraper.py
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scraper.meme_scraper import KnowYourMemeScraper


def main():
    """Test the meme scraper with a few memes."""
    print("=" * 50)
    print("🔬 Testing KnowYourMeme Scraper")
    print("=" * 50)
    
    # Create scraper with output directory
    output_dir = project_root / "meme_data"
    
    with KnowYourMemeScraper(output_dir=str(output_dir)) as scraper:
        # Scrape 3 memes for testing
        saved_files = scraper.scrape_memes(
            count=3,
            download_images=True,
            delay=1.5  # Be nice to the server
        )
        
        print("\n" + "=" * 50)
        print("📁 Saved files:")
        for f in saved_files:
            print(f"  - {f}")
        
        # Show sample data
        if saved_files:
            import json
            print("\n" + "=" * 50)
            print("📋 Sample meme data:")
            with open(saved_files[0], "r", encoding="utf-8") as f:
                data = json.load(f)
                print(f"  Name: {data.get('name')}")
                print(f"  Status: {data.get('status')}")
                print(f"  Year: {data.get('year')}")
                print(f"  Tags: {', '.join(data.get('tags', [])[:5])}")
                about = data.get('about', '')
                if about:
                    print(f"  About: {about[:200]}...")


if __name__ == "__main__":
    main()
