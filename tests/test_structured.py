"""Test structured sections parsing."""
import sys
sys.path.insert(0, '.')

from scraper.meme_scraper import KnowYourMemeScraper

s = KnowYourMemeScraper()
m = s.parse_meme_page('https://knowyourmeme.com/memes/druski-ravens-edit')

print(f"Spread sections: {len(m.spread_sections)}")
print(f"Origin sections: {len(m.origin_sections)}")
print()

for i, block in enumerate(m.spread_sections[:5]):
    text = block.get("text", "")
    imgs = block.get("images", [])
    vids = block.get("videos", [])
    print(f"Block {i+1}:")
    print(f"  Text: {text[:80]}..." if len(text) > 80 else f"  Text: {text}")
    print(f"  Images: {len(imgs)}")
    if imgs:
        print(f"    - {imgs[0][:60]}...")
    print()
