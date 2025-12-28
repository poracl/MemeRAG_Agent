"""
Qdrant Manager - CRUD operations for Qdrant vector database.
"""
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams,
    Distance,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue
)
from src.config import QDRANT_HOST, QDRANT_PORT, EMBEDDING_DIMENSIONS


class QdrantManager:
    """Manager for Qdrant vector database operations."""
    
    def __init__(self, host: str = None, port: int = None):
        self.host = host or QDRANT_HOST
        self.port = port or QDRANT_PORT
        self.client = QdrantClient(host=self.host, port=self.port)
    
    def create_collection(
        self, 
        collection_name: str,
        vector_size: int = None,
        distance: Distance = Distance.COSINE
    ) -> bool:
        """
        Create a new collection if it doesn't exist.
        
        Args:
            collection_name: Name of the collection
            vector_size: Dimension of vectors (default: text-embedding-3-large = 3072)
            distance: Distance metric (default: COSINE)
            
        Returns:
            True if created, False if already exists
        """
        vector_size = vector_size or EMBEDDING_DIMENSIONS
        
        if self.collection_exists(collection_name):
            return False
        
        self.client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=distance
            )
        )
        return True
    
    def collection_exists(self, collection_name: str) -> bool:
        """Check if collection exists."""
        collections = self.client.get_collections().collections
        return any(c.name == collection_name for c in collections)
    
    def delete_collection(self, collection_name: str) -> bool:
        """Delete a collection."""
        if not self.collection_exists(collection_name):
            return False
        self.client.delete_collection(collection_name)
        return True
    
    def upsert_vectors(
        self,
        collection_name: str,
        ids: List[str],
        vectors: List[List[float]],
        payloads: List[Dict[str, Any]] = None
    ) -> None:
        """
        Upsert vectors into collection.
        
        Args:
            collection_name: Target collection
            ids: List of point IDs
            vectors: List of embedding vectors
            payloads: Optional metadata for each point
        """
        points = [
            PointStruct(
                id=id_,
                vector=vector,
                payload=payload or {}
            )
            for id_, vector, payload in zip(
                ids, 
                vectors, 
                payloads or [{}] * len(ids)
            )
        ]
        
        self.client.upsert(
            collection_name=collection_name,
            points=points
        )
    
    def search(
        self,
        collection_name: str,
        query_vector: List[float],
        limit: int = 5,
        score_threshold: float = None,
        filter_conditions: Dict[str, Any] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar vectors.
        
        Args:
            collection_name: Collection to search
            query_vector: Query embedding vector
            limit: Maximum number of results
            score_threshold: Minimum similarity score
            filter_conditions: Optional filter by payload fields
            
        Returns:
            List of search results with id, score, and payload
        """
        search_filter = None
        if filter_conditions:
            must = [
                FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in filter_conditions.items()
            ]
            search_filter = Filter(must=must)
        
        results = self.client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=limit,
            score_threshold=score_threshold,
            query_filter=search_filter
        ).points
        
        return [
            {
                "id": r.id,
                "score": r.score,
                "payload": r.payload
            }
            for r in results
        ]
    
    def get_collection_info(self, collection_name: str) -> Optional[Dict[str, Any]]:
        """Get collection info including vector count."""
        if not self.collection_exists(collection_name):
            return None
        
        info = self.client.get_collection(collection_name)
        return {
            "name": collection_name,
            "points_count": info.points_count,
            "status": info.status
        }
    
    def delete_points(
        self, 
        collection_name: str, 
        ids: List[str]
    ) -> None:
        """Delete points by IDs."""
        self.client.delete(
            collection_name=collection_name,
            points_selector=ids
        )


# Singleton instance
_qdrant_manager = None

def get_qdrant_manager() -> QdrantManager:
    """Get or create the Qdrant manager singleton."""
    global _qdrant_manager
    if _qdrant_manager is None:
        _qdrant_manager = QdrantManager()
    return _qdrant_manager
