"""Scrape 50 memes from KnowYourMeme."""
import sys
sys.path.insert(0, '.')

from scraper.meme_scraper import KnowYourMemeScraper

print("🚀 Starting bulk meme scraping...")
print("=" * 50)

with KnowYourMemeScraper() as scraper:
    saved = scraper.scrape_memes(
        count=50,
        download_images=True,
        delay=1.0,  # 1 sec between memes
        page_delay=2.0  # 2 sec between pages
    )

print()
print("=" * 50)
print(f"✅ Done! Saved {len(saved)} meme files")
