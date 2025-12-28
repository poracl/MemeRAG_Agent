"""Scrape 500 memes from KnowYourMeme."""
import sys
sys.path.insert(0, '.')

from scraper.meme_scraper import KnowYourMemeScraper

print("🚀 Starting bulk meme scraping (500 memes)...")
print("=" * 50)
print("⏱️  Estimated time: ~20-25 minutes")
print("📁 Output: ./meme_data/")
print("💾 Images will be downloaded to ./meme_data/images/")
print("=" * 50)

with KnowYourMemeScraper() as scraper:
    saved = scraper.scrape_memes(
        count=500,
        download_images=True,
        delay=1.5,  # 1.5 sec between memes (be nice to server)
        page_delay=2.0,  # 2 sec between pages
        skip_existing=True  # Skip already scraped memes
    )

print()
print("=" * 50)
print(f"✅ Done! Saved {len(saved)} new meme files")
print(f"📊 Total memes in registry: check ./meme_data/registry.json")
