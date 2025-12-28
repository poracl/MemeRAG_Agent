"""
KnowYourMeme Scraper - Parser for meme information.
Updated with correct selectors from browser analysis.
"""
import os
import json
import time
import httpx
import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
from bs4 import BeautifulSoup
from urllib.parse import urljoin


@dataclass
class MemeData:
    """Data structure for a meme entry."""
    id: str
    name: str
    url: str
    status: Optional[str] = None
    origin: Optional[str] = None
    year: Optional[str] = None
    type: Optional[str] = None
    about: Optional[str] = None
    origin_description: Optional[str] = None
    spread: Optional[str] = None
    image_url: Optional[str] = None
    video_urls: List[str] = None
    tags: List[str] = None
    external_references: List[Dict[str, str]] = None
    # New: Multiple images from different sections
    spread_images: List[str] = None  # Images from Spread section
    template_images: List[str] = None  # Template images
    gallery_images: List[str] = None  # Gallery/example images
    # Structured content: text paired with images
    spread_sections: List[Dict[str, Any]] = None  # [{text, images, videos}, ...]
    origin_sections: List[Dict[str, Any]] = None
    
    def __post_init__(self):
        if self.video_urls is None:
            self.video_urls = []
        if self.tags is None:
            self.tags = []
        if self.external_references is None:
            self.external_references = []
        if self.spread_images is None:
            self.spread_images = []
        if self.template_images is None:
            self.template_images = []
        if self.gallery_images is None:
            self.gallery_images = []
        if self.spread_sections is None:
            self.spread_sections = []
        if self.origin_sections is None:
            self.origin_sections = []
    
    def to_dict(self) -> dict:
        return asdict(self)


class KnowYourMemeScraper:
    """Scraper for KnowYourMeme.com"""
    
    BASE_URL = "https://knowyourmeme.com"
    
    def __init__(self, output_dir: str = "./meme_data"):
        self.output_dir = output_dir
        self.images_dir = os.path.join(output_dir, "images")
        self.registry_file = os.path.join(output_dir, "registry.json")
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.images_dir, exist_ok=True)
        
        # Load registry of already scraped memes
        self.registry = self._load_registry()
        
        self.client = httpx.Client(
            timeout=30.0,
            follow_redirects=True,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
                "Accept-Encoding": "gzip, deflate, br",
                "Connection": "keep-alive",
                "Upgrade-Insecure-Requests": "1",
                "Sec-Fetch-Dest": "document",
                "Sec-Fetch-Mode": "navigate",
                "Sec-Fetch-Site": "none",
                "Sec-Fetch-User": "?1",
                "Cache-Control": "max-age=0",
            }
        )
    
    def _load_registry(self) -> Dict[str, Any]:
        """Load registry of scraped memes."""
        if os.path.exists(self.registry_file):
            try:
                with open(self.registry_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except:
                pass
        return {"scraped_ids": [], "scraped_urls": []}
    
    def _save_registry(self):
        """Save registry to disk."""
        with open(self.registry_file, "w", encoding="utf-8") as f:
            json.dump(self.registry, f, ensure_ascii=False, indent=2)
    
    def is_scraped(self, meme_url: str) -> bool:
        """Check if a meme URL was already scraped."""
        return meme_url in self.registry.get("scraped_urls", [])
    
    def mark_scraped(self, meme_id: str, meme_url: str):
        """Mark a meme as scraped in registry."""
        if meme_id not in self.registry["scraped_ids"]:
            self.registry["scraped_ids"].append(meme_id)
        if meme_url not in self.registry["scraped_urls"]:
            self.registry["scraped_urls"].append(meme_url)
        self._save_registry()
    
    def get_meme_list(self, page: int = 1, limit: int = 10) -> List[Dict[str, str]]:
        """
        Get list of memes from the main listing page.
        
        Args:
            page: Page number (1-indexed)
            limit: Number of memes to return
            
        Returns:
            List of dicts with 'name' and 'url' keys
        """
        url = f"{self.BASE_URL}/memes" if page == 1 else f"{self.BASE_URL}/memes/page/{page}"
        
        response = self.client.get(url)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, "html.parser")
        
        memes = []
        
        # Method 1: Find h3 inside anchor tags (from browser analysis)
        for h3 in soup.select("h3"):
            link = h3.find_parent("a")
            if link and "/memes/" in link.get("href", ""):
                href = link.get("href")
                if href and "/memes/page/" not in href:
                    name = h3.get_text(strip=True)
                    if name:
                        memes.append({
                            "name": name,
                            "url": urljoin(self.BASE_URL, href)
                        })
        
        # Method 2: Fallback - find links containing /memes/ with image
        if not memes:
            for link in soup.select("a[href*='/memes/']"):
                href = link.get("href", "")
                if "/memes/page/" in href or href.endswith("/memes"):
                    continue
                img = link.find("img")
                if img:
                    name = link.get_text(strip=True) or href.split("/")[-1].replace("-", " ").title()
                    memes.append({
                        "name": name,
                        "url": urljoin(self.BASE_URL, href)
                    })
        
        # Deduplicate
        seen = set()
        unique_memes = []
        for m in memes:
            if m["url"] not in seen:
                seen.add(m["url"])
                unique_memes.append(m)
        
        return unique_memes[:limit]
    
    def _get_section_text(self, soup: BeautifulSoup, section_id: str) -> Optional[str]:
        """Extract text from a section by its h2 id."""
        # Try finding by ID
        h2 = soup.find("h2", id=section_id)
        if not h2:
            # Try finding by text content
            for h2_elem in soup.find_all("h2"):
                if section_id.lower() in h2_elem.get_text().lower():
                    h2 = h2_elem
                    break
        
        if not h2:
            return None
        
        # Collect text from following siblings until next h2
        paragraphs = []
        for sibling in h2.find_next_siblings():
            if sibling.name == "h2":
                break
            if sibling.name in ["p", "div"]:
                text = sibling.get_text(strip=True)
                if text:
                    paragraphs.append(text)
        
        return "\n\n".join(paragraphs) if paragraphs else None
    
    def _get_section_images(self, soup: BeautifulSoup, section_id: str) -> List[str]:
        """Extract images from a section (e.g., Spread, Template)."""
        images = []
        
        # Find section heading
        h2 = soup.find("h2", id=section_id)
        if not h2:
            for h2_elem in soup.find_all("h2"):
                if section_id.lower() in h2_elem.get_text().lower():
                    h2 = h2_elem
                    break
        
        if not h2:
            return images
        
        # Collect images from following siblings until next h2
        for sibling in h2.find_next_siblings():
            if sibling.name == "h2":
                break
            # Find all img tags in this sibling
            for img in sibling.select("img"):
                img_url = img.get("data-src") or img.get("src")
                if img_url and "blank.gif" not in img_url:
                    if img_url.startswith("//"):
                        img_url = "https:" + img_url
                    images.append(img_url)
        
        # Deduplicate while preserving order
        return list(dict.fromkeys(images))
    
    def _get_structured_section(self, soup: BeautifulSoup, section_id: str) -> List[Dict[str, Any]]:
        """
        Extract structured content from a section, pairing text with related images.
        
        Returns list of blocks, each with:
        - text: paragraph text
        - images: list of image URLs immediately following the text
        - videos: list of video URLs (YouTube iframes)
        """
        blocks = []
        
        # Find section heading
        h2 = soup.find("h2", id=section_id)
        if not h2:
            for h2_elem in soup.find_all("h2"):
                if section_id.lower() in h2_elem.get_text().lower():
                    h2 = h2_elem
                    break
        
        if not h2:
            return blocks
        
        # Accumulate text, flush when we hit media
        text_buffer = []
        
        for sibling in h2.find_next_siblings():
            if sibling.name == "h2":
                break
            
            # Check for paragraph text
            if sibling.name == "p":
                text = sibling.get_text(strip=True)
                if text and text != "\xa0":  # Skip empty or nbsp
                    text_buffer.append(text)
            
            # Check for image (center > a > img or a.photo > img)
            elif sibling.name in ["center", "div"] or (sibling.name == "a" and sibling.select_one("img")):
                images = []
                videos = []
                
                # Find images
                for img in sibling.select("img"):
                    img_url = img.get("data-src") or img.get("src")
                    if img_url and "blank.gif" not in img_url:
                        if img_url.startswith("//"):
                            img_url = "https:" + img_url
                        images.append(img_url)
                
                # Find iframes (videos)
                for iframe in sibling.select("iframe"):
                    src = iframe.get("src", "")
                    if "youtube" in src or "youtu.be" in src:
                        videos.append(src)
                
                # If we found media, flush the text buffer
                if images or videos:
                    blocks.append({
                        "text": "\n\n".join(text_buffer) if text_buffer else "",
                        "images": images,
                        "videos": videos
                    })
                    text_buffer = []
            
            # Check for standalone iframe
            elif sibling.name == "iframe":
                src = sibling.get("src", "")
                if "youtube" in src or "youtu.be" in src:
                    blocks.append({
                        "text": "\n\n".join(text_buffer) if text_buffer else "",
                        "images": [],
                        "videos": [src]
                    })
                    text_buffer = []
        
        # Flush any remaining text
        if text_buffer:
            blocks.append({
                "text": "\n\n".join(text_buffer),
                "images": [],
                "videos": []
            })
        
        return blocks
    
    def parse_meme_page(self, url: str) -> Optional[MemeData]:
        """
        Parse a single meme page.
        
        Args:
            url: Full URL to meme page
            
        Returns:
            MemeData object or None if parsing fails
        """
        try:
            response = self.client.get(url)
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            print(f"Failed to fetch {url}: {e}")
            return None
        
        soup = BeautifulSoup(response.text, "html.parser")
        
        # Extract meme ID from URL
        meme_id = url.rstrip("/").split("/")[-1]
        # Clean ID for filesystem
        meme_id = re.sub(r'[^\w\-]', '_', meme_id)
        
        # Name (h1 tag)
        name_elem = soup.select_one("h1")
        name = name_elem.get_text(strip=True) if name_elem else meme_id.replace("-", " ").title()
        
        # Status badge
        status_elem = soup.select_one(".entry-status, .status, [class*='badge']")
        status = status_elem.get_text(strip=True) if status_elem else None
        
        # Main image (.photo.left.wide img or similar)
        image_url = None
        for selector in [".photo.left.wide img", ".entry-image img", ".entry img.photo", "img.full-image"]:
            image_elem = soup.select_one(selector)
            if image_elem:
                image_url = image_elem.get("data-src") or image_elem.get("src")
                if image_url:
                    break
        
        # About section
        about = self._get_section_text(soup, "about")
        
        # Origin section  
        origin_description = self._get_section_text(soup, "origin")
        
        # Spread section
        spread = self._get_section_text(soup, "spread")
        
        # Entry details (from aside or details section)
        details = {}
        for dt in soup.select("dt"):
            key = dt.get_text(strip=True).lower().rstrip(":")
            dd = dt.find_next_sibling("dd")
            if dd:
                details[key] = dd.get_text(strip=True)
        
        # Tags (.tags a)
        tags = []
        for tag in soup.select(".tags a, a.tag"):
            tag_text = tag.get_text(strip=True)
            if tag_text:
                tags.append(tag_text)
        
        # Remove duplicates while preserving order
        tags = list(dict.fromkeys(tags))
        
        # Video URLs (YouTube embeds)
        video_urls = []
        for iframe in soup.select("iframe"):
            src = iframe.get("src", "")
            if "youtube" in src or "youtu.be" in src or "vimeo" in src:
                video_urls.append(src)
        
        # External references
        references = []
        ref_section = soup.select_one("#external-references, h2#external-references")
        if ref_section:
            for sibling in ref_section.find_next_siblings():
                if sibling.name == "h2":
                    break
                for ref in sibling.select("a[href]"):
                    href = ref.get("href", "")
                    if href and not href.startswith("#") and "knowyourmeme.com" not in href:
                        references.append({
                            "text": ref.get_text(strip=True),
                            "url": href
                        })
        
        # Extract images from Spread section
        spread_images = self._get_section_images(soup, "spread")
        
        # Extract images from Template section
        template_images = self._get_section_images(soup, "template")
        
        # Extract gallery images (first 10)
        gallery_images = []
        for photo_link in soup.select("a.photo img")[:10]:
            img_url = photo_link.get("data-src") or photo_link.get("src")
            if img_url and "blank.gif" not in img_url:
                if img_url.startswith("//"):
                    img_url = "https:" + img_url
                gallery_images.append(img_url)
        
        # Deduplicate gallery (remove any that are in spread or template)
        all_section_images = set(spread_images + template_images + ([image_url] if image_url else []))
        gallery_images = [img for img in gallery_images if img not in all_section_images][:10]
        
        # Extract structured sections (text + images paired)
        spread_sections = self._get_structured_section(soup, "spread")
        origin_sections = self._get_structured_section(soup, "origin")
        
        return MemeData(
            id=meme_id,
            name=name,
            url=url,
            status=status,
            origin=details.get("origin"),
            year=details.get("year"),
            type=details.get("type"),
            about=about,
            origin_description=origin_description,
            spread=spread,
            image_url=image_url,
            video_urls=video_urls,
            tags=tags,
            external_references=references,
            spread_images=spread_images,
            template_images=template_images,
            gallery_images=gallery_images,
            spread_sections=spread_sections,
            origin_sections=origin_sections
        )
    
    def download_image(self, url: str, meme_id: str) -> Optional[str]:
        """Download meme image and save locally."""
        if not url:
            return None
        
        # Fix relative URLs
        if url.startswith("//"):
            url = "https:" + url
        elif not url.startswith("http"):
            url = urljoin(self.BASE_URL, url)
        
        try:
            response = self.client.get(url)
            response.raise_for_status()
            
            # Determine extension
            content_type = response.headers.get("content-type", "")
            ext = ".jpg"
            if "png" in content_type:
                ext = ".png"
            elif "gif" in content_type:
                ext = ".gif"
            elif "webp" in content_type:
                ext = ".webp"
            
            filename = f"{meme_id}{ext}"
            filepath = os.path.join(self.images_dir, filename)
            
            with open(filepath, "wb") as f:
                f.write(response.content)
            
            return filepath
        except Exception as e:
            print(f"  ⚠️ Failed to download image: {e}")
            return None
    
    def save_meme(self, meme: MemeData, download_images: bool = True, max_images_per_section: int = 5) -> str:
        """
        Save meme data to JSON file with images in dedicated folder.
        
        Args:
            meme: MemeData object
            download_images: Whether to download images
            max_images_per_section: Max images to download per section
            
        Returns:
            Path to saved JSON file
        """
        meme_dict = meme.to_dict()
        
        if download_images:
            # Create meme-specific folder
            meme_folder = os.path.join(self.images_dir, meme.id)
            os.makedirs(meme_folder, exist_ok=True)
            
            downloaded = {"main": None, "spread": [], "template": [], "gallery": []}
            
            # Download main image
            if meme.image_url:
                local_main = self._download_to_folder(meme.image_url, meme_folder, "main")
                if local_main:
                    downloaded["main"] = local_main
            
            # Download spread images
            for i, url in enumerate(meme.spread_images[:max_images_per_section]):
                local = self._download_to_folder(url, meme_folder, f"spread_{i+1}")
                if local:
                    downloaded["spread"].append(local)
            
            # Download template images
            for i, url in enumerate(meme.template_images[:max_images_per_section]):
                local = self._download_to_folder(url, meme_folder, f"template_{i+1}")
                if local:
                    downloaded["template"].append(local)
            
            # Download gallery images
            for i, url in enumerate(meme.gallery_images[:max_images_per_section]):
                local = self._download_to_folder(url, meme_folder, f"gallery_{i+1}")
                if local:
                    downloaded["gallery"].append(local)
            
            meme_dict["local_images"] = downloaded
            meme_dict["local_image_path"] = downloaded["main"]  # Backwards compatibility
        
        # Save JSON
        filepath = os.path.join(self.output_dir, f"{meme.id}.json")
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(meme_dict, f, ensure_ascii=False, indent=2)
        
        return filepath
    
    def _download_to_folder(self, url: str, folder: str, name: str) -> Optional[str]:
        """Download image to specific folder with given name."""
        if not url:
            return None
        
        # Fix URLs
        if url.startswith("//"):
            url = "https:" + url
        elif not url.startswith("http"):
            url = urljoin(self.BASE_URL, url)
        
        try:
            response = self.client.get(url)
            response.raise_for_status()
            
            # Determine extension
            content_type = response.headers.get("content-type", "")
            ext = ".jpg"
            if "png" in content_type:
                ext = ".png"
            elif "gif" in content_type:
                ext = ".gif"
            elif "webp" in content_type:
                ext = ".webp"
            
            filepath = os.path.join(folder, f"{name}{ext}")
            with open(filepath, "wb") as f:
                f.write(response.content)
            
            return filepath
        except Exception:
            return None
    
    def scrape_memes(
        self,
        count: int = 5,
        download_images: bool = True,
        delay: float = 1.0,
        page_delay: float = 2.0,
        skip_existing: bool = True
    ) -> List[str]:
        """
        Scrape multiple memes and save to disk.
        
        Args:
            count: Number of memes to scrape (supports pagination for 50-100+)
            download_images: Whether to download images
            delay: Delay between meme requests (seconds)
            page_delay: Delay between page requests (seconds)
            skip_existing: Skip memes already in registry (default: True)
            
        Returns:
            List of saved file paths
        """
        print(f"📥 Collecting {count} memes from KnowYourMeme...")
        
        all_meme_links = []
        page = 1
        memes_per_page = 16  # KnowYourMeme shows ~16 per page
        
        # Collect meme links from multiple pages if needed
        while len(all_meme_links) < count:
            print(f"   📄 Fetching page {page}...")
            page_links = self.get_meme_list(page=page, limit=memes_per_page)
            
            if not page_links:
                print(f"   ⚠️ No more memes found on page {page}")
                break
            
            all_meme_links.extend(page_links)
            print(f"   ✅ Found {len(page_links)} memes (total: {len(all_meme_links)})")
            
            if len(all_meme_links) >= count:
                break
            
            page += 1
            time.sleep(page_delay)  # Be nice to the server between pages
        
        # Trim to requested count
        meme_links = all_meme_links[:count]
        
        if not meme_links:
            print("❌ No memes found! The site may be blocking requests.")
            return []
        
        print(f"\n✅ Collected {len(meme_links)} meme links")
        
        # Filter out already scraped memes
        if skip_existing:
            new_meme_links = [l for l in meme_links if not self.is_scraped(l["url"])]
            skipped = len(meme_links) - len(new_meme_links)
            if skipped > 0:
                print(f"⏭️ Skipping {skipped} already scraped memes")
            meme_links = new_meme_links
        
        if not meme_links:
            print("✅ All memes already scraped!")
            return []
        
        print(f"🚀 Scraping {len(meme_links)} new memes with {delay}s delay...\n")
        
        saved_files = []
        
        for i, link in enumerate(meme_links, 1):
            print(f"[{i}/{len(meme_links)}] {link['name']}")
            
            meme = self.parse_meme_page(link["url"])
            if meme:
                filepath = self.save_meme(meme, download_images=download_images)
                saved_files.append(filepath)
                # Mark as scraped in registry
                self.mark_scraped(meme.id, link["url"])
                print(f"   ✅ Saved ({meme.origin or 'unknown origin'}, {meme.year or 'unknown year'})")
            else:
                print(f"   ❌ Failed to parse")
            
            if i < len(meme_links):
                time.sleep(delay)
            
            # Progress update every 10 memes
            if i % 10 == 0:
                print(f"\n📊 Progress: {i}/{len(meme_links)} ({len(saved_files)} saved)\n")
        
        print(f"\n{'='*50}")
        print(f"✅ Scraped {len(saved_files)}/{count} memes to {self.output_dir}")
        return saved_files
    
    def close(self):
        """Close HTTP client."""
        self.client.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        self.close()
