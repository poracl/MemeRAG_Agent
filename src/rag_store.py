"""
RAG Store - High-level interface for document storage and retrieval.
"""
import uuid
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from src.qdrant_manager import get_qdrant_manager, QdrantManager
from src.embedding_service import get_embedding_service, EmbeddingService
from src.config import DEFAULT_COLLECTION_NAME


@dataclass
class Document:
    """Document with content and metadata."""
    content: str
    metadata: Dict[str, Any] = None
    id: str = None
    
    def __post_init__(self):
        if self.id is None:
            self.id = str(uuid.uuid4())
        if self.metadata is None:
            self.metadata = {}


@dataclass
class SearchResult:
    """Search result with document and relevance score."""
    document: Document
    score: float


class RAGStore:
    """High-level RAG storage interface for documents."""
    
    def __init__(
        self,
        collection_name: str = None,
        qdrant_manager: QdrantManager = None,
        embedding_service: EmbeddingService = None
    ):
        self.collection_name = collection_name or DEFAULT_COLLECTION_NAME
        self.qdrant = qdrant_manager or get_qdrant_manager()
        self.embeddings = embedding_service or get_embedding_service()
        
        # Ensure collection exists
        self.qdrant.create_collection(self.collection_name)
    
    def add_documents(
        self, 
        documents: List[Document],
        batch_size: int = 100
    ) -> List[str]:
        """
        Add documents to the store.
        
        Args:
            documents: List of documents to add
            batch_size: Number of documents to process at once
            
        Returns:
            List of document IDs
        """
        all_ids = []
        
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            
            # Create embeddings
            texts = [doc.content for doc in batch]
            vectors = self.embeddings.embed_batch(texts)
            
            # Prepare payloads
            ids = [doc.id for doc in batch]
            payloads = [
                {"content": doc.content, **doc.metadata}
                for doc in batch
            ]
            
            # Store in Qdrant
            self.qdrant.upsert_vectors(
                collection_name=self.collection_name,
                ids=ids,
                vectors=vectors,
                payloads=payloads
            )
            
            all_ids.extend(ids)
        
        return all_ids
    
    def add_texts(
        self,
        texts: List[str],
        metadatas: List[Dict[str, Any]] = None
    ) -> List[str]:
        """
        Add texts to the store (convenience method).
        
        Args:
            texts: List of text strings
            metadatas: Optional list of metadata dicts
            
        Returns:
            List of document IDs
        """
        metadatas = metadatas or [{}] * len(texts)
        documents = [
            Document(content=text, metadata=meta)
            for text, meta in zip(texts, metadatas)
        ]
        return self.add_documents(documents)
    
    def search(
        self,
        query: str,
        limit: int = 5,
        score_threshold: float = None,
        filter_metadata: Dict[str, Any] = None
    ) -> List[SearchResult]:
        """
        Search for similar documents.
        
        Args:
            query: Search query text
            limit: Maximum number of results
            score_threshold: Minimum similarity score
            filter_metadata: Filter by metadata fields
            
        Returns:
            List of SearchResult objects
        """
        # Create query embedding
        query_vector = self.embeddings.embed(query)
        
        # Search in Qdrant
        results = self.qdrant.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=limit,
            score_threshold=score_threshold,
            filter_conditions=filter_metadata
        )
        
        # Convert to SearchResult objects
        return [
            SearchResult(
                document=Document(
                    id=r["id"],
                    content=r["payload"].get("content", ""),
                    metadata={k: v for k, v in r["payload"].items() if k != "content"}
                ),
                score=r["score"]
            )
            for r in results
        ]
    
    def delete(self, document_ids: List[str]) -> None:
        """Delete documents by IDs."""
        self.qdrant.delete_points(self.collection_name, document_ids)
    
    def get_stats(self) -> Optional[Dict[str, Any]]:
        """Get collection statistics."""
        return self.qdrant.get_collection_info(self.collection_name)


# Singleton instance
_rag_store = None

def get_rag_store(collection_name: str = None) -> RAGStore:
    """Get or create the RAG store singleton."""
    global _rag_store
    if _rag_store is None or (collection_name and _rag_store.collection_name != collection_name):
        _rag_store = RAGStore(collection_name=collection_name)
    return _rag_store
