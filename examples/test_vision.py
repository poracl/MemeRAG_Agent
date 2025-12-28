"""
Test script for vision analysis of memes.

Usage:
    python examples/test_vision.py
"""
import sys
import json
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.vision_service import get_vision_service, VisionAnalysisService


def main():
    """Test vision analysis on scraped meme images."""
    print("=" * 50)
    print("🔬 Testing Vision Analysis for Memes")
    print("=" * 50)
    
    # Find scraped memes
    meme_data_dir = project_root / "meme_data"
    images_dir = meme_data_dir / "images"
    
    if not images_dir.exists():
        print("❌ No images found. Run test_scraper.py first.")
        return
    
    # List available images
    images = list(images_dir.glob("*"))
    if not images:
        print("❌ No images in meme_data/images/")
        return
    
    print(f"📷 Found {len(images)} images")
    print(f"\n📋 Available vision models: {list(VisionAnalysisService.MODELS.keys())}")
    
    # Initialize vision service (uses free qwen2.5-vl by default)
    print("\n🔧 Initializing vision service...")
    try:
        vision = get_vision_service()
        print(f"   Using model: {vision.model}")
    except ValueError as e:
        print(f"❌ {e}")
        print("   Please set OPENROUTER_API_KEY in .env file")
        return
    
    # Analyze first image
    image_path = images[0]
    meme_id = image_path.stem
    
    print(f"\n🖼️ Analyzing: {image_path.name}")
    print("-" * 50)
    
    try:
        result = vision.analyze_meme(
            image_source=str(image_path),
            meme_name=meme_id.replace("-", " ").replace("_", " ").title()
        )
        
        print("📝 Analysis Result:")
        print(result["image_description"])
        print(f"\n🤖 Model used: {result['analyzed_with_model']}")
        
        # Update the corresponding JSON file with the description
        json_path = meme_data_dir / f"{meme_id}.json"
        if json_path.exists():
            with open(json_path, "r", encoding="utf-8") as f:
                meme_data = json.load(f)
            
            meme_data["image_description"] = result["image_description"]
            meme_data["vision_model"] = result["analyzed_with_model"]
            
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(meme_data, f, ensure_ascii=False, indent=2)
            
            print(f"\n✅ Updated {json_path.name} with image description")
        
    except Exception as e:
        print(f"❌ Error analyzing image: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
