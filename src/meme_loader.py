"""
Meme RAG Loader - Load meme data into Qdrant for semantic search.
"""
import json
from pathlib import Path
from typing import List, Optional

from src.rag_store import get_rag_store, Document, RAGStore
from src.vision_service import get_vision_service


class MemeRAGLoader:
    """Load meme data into Qdrant RAG store."""
    
    COLLECTION_NAME = "memes"
    
    def __init__(self, meme_data_dir: str = "./meme_data"):
        self.meme_data_dir = Path(meme_data_dir)
        self.rag_store = get_rag_store(collection_name=self.COLLECTION_NAME)
    
    def load_meme_json(self, json_path: Path) -> Optional[dict]:
        """Load meme data from JSON file."""
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading {json_path}: {e}")
            return None
    
    def meme_to_document(self, meme_data: dict) -> Document:
        """
        Convert meme data to a Document for RAG.
        
        Combines all text fields into searchable content.
        """
        # Build comprehensive text content for embedding
        content_parts = []
        
        # Name and basic info - prefer 'id' as it contains the actual meme name
        meme_id = meme_data.get("id", "")
        name = meme_id.replace("-", " ").title() if meme_id else meme_data.get("name", "Unknown")
        content_parts.append(f"Meme: {name}")
        
        if meme_data.get("year"):
            content_parts.append(f"Year: {meme_data['year']}")
        
        if meme_data.get("origin"):
            content_parts.append(f"Origin: {meme_data['origin']}")
        
        if meme_data.get("type"):
            content_parts.append(f"Type: {meme_data['type']}")
        
        # About section
        if meme_data.get("about"):
            content_parts.append(f"\nAbout:\n{meme_data['about']}")
        
        # Origin description
        if meme_data.get("origin_description"):
            content_parts.append(f"\nOrigin:\n{meme_data['origin_description']}")
        
        # Spread
        if meme_data.get("spread"):
            # Truncate if too long
            spread = meme_data["spread"]
            if len(spread) > 2000:
                spread = spread[:2000] + "..."
            content_parts.append(f"\nSpread:\n{spread}")
        
        # Image description from vision model
        if meme_data.get("image_description"):
            content_parts.append(f"\nImage Description:\n{meme_data['image_description']}")
        
        # Tags
        if meme_data.get("tags"):
            content_parts.append(f"\nTags: {', '.join(meme_data['tags'])}")
        
        content = "\n".join(content_parts)
        
        # Build metadata (non-text fields for filtering and retrieval)
        metadata = {
            "meme_id": meme_data.get("id", ""),
            "name": name,  # Use the formatted name
            "url": meme_data.get("url", ""),
            "year": meme_data.get("year", ""),
            "origin": meme_data.get("origin", ""),
            "type": meme_data.get("type", ""),
            "image_url": meme_data.get("image_url", ""),
            "local_image_path": meme_data.get("local_image_path", ""),
            "has_image_description": bool(meme_data.get("image_description")),
            # External references (source URLs)
            "external_references": meme_data.get("external_references", []),
            # Video URLs
            "video_urls": meme_data.get("video_urls", []),
            # Tags for filtering
            "tags": meme_data.get("tags", []),
        }
        
        return Document(
            # Don't set custom ID - let Document generate UUID (Qdrant requires UUID or int)
            content=content,
            metadata=metadata
        )
    
    def analyze_missing_images(self, analyze: bool = True) -> int:
        """
        Analyze images that don't have descriptions yet.
        
        Args:
            analyze: Whether to actually run vision analysis
            
        Returns:
            Number of images analyzed
        """
        if not analyze:
            return 0
        
        vision = get_vision_service()
        analyzed_count = 0
        
        for json_path in self.meme_data_dir.glob("*.json"):
            meme_data = self.load_meme_json(json_path)
            if not meme_data:
                continue
            
            # Skip if already has description
            if meme_data.get("image_description"):
                continue
            
            # Check for local image
            local_image = meme_data.get("local_image_path")
            if not local_image or not Path(local_image).exists():
                continue
            
            print(f"🔍 Analyzing image for: {meme_data.get('name', json_path.stem)}")
            
            try:
                result = vision.analyze_meme(
                    image_source=local_image,
                    meme_name=meme_data.get("name")
                )
                
                meme_data["image_description"] = result["image_description"]
                meme_data["vision_model"] = result["analyzed_with_model"]
                
                # Save updated JSON
                with open(json_path, "w", encoding="utf-8") as f:
                    json.dump(meme_data, f, ensure_ascii=False, indent=2)
                
                analyzed_count += 1
                print(f"   ✅ Added image description")
                
            except Exception as e:
                print(f"   ❌ Error: {e}")
        
        return analyzed_count
    
    def load_all_memes(self, analyze_images: bool = False) -> List[str]:
        """
        Load all memes from meme_data directory into Qdrant.
        
        Args:
            analyze_images: Whether to analyze images without descriptions first
            
        Returns:
            List of loaded document IDs
        """
        # First analyze any missing image descriptions
        if analyze_images:
            self.analyze_missing_images(analyze=True)
        
        documents = []
        
        for json_path in self.meme_data_dir.glob("*.json"):
            meme_data = self.load_meme_json(json_path)
            if meme_data:
                doc = self.meme_to_document(meme_data)
                documents.append(doc)
                print(f"📄 Prepared: {meme_data.get('name', json_path.stem)}")
        
        if not documents:
            print("❌ No memes found to load")
            return []
        
        # Add all documents to RAG store
        print(f"\n⏳ Adding {len(documents)} memes to Qdrant...")
        ids = self.rag_store.add_documents(documents)
        
        print(f"✅ Loaded {len(ids)} memes into collection '{self.COLLECTION_NAME}'")
        
        # Show stats
        stats = self.rag_store.get_stats()
        if stats:
            print(f"📊 Collection stats: {stats['points_count']} documents")
        
        return ids
    
    def search_memes(self, query: str, limit: int = 5) -> List[dict]:
        """
        Search for memes by semantic similarity.
        
        Args:
            query: Search query
            limit: Max results
            
        Returns:
            List of search results
        """
        results = self.rag_store.search(query=query, limit=limit)
        
        return [
            {
                "name": r.document.metadata.get("name"),
                "score": r.score,
                "url": r.document.metadata.get("url"),
                "content_preview": r.document.content[:200] + "..."
            }
            for r in results
        ]


def get_meme_loader(meme_data_dir: str = None) -> MemeRAGLoader:
    """Get meme RAG loader instance."""
    if meme_data_dir:
        return MemeRAGLoader(meme_data_dir=meme_data_dir)
    return MemeRAGLoader()
