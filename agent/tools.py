"""
RAG Tools for LangGraph Agent.
"""
from typing import List, Optional
from langchain_core.tools import tool

from src.rag_store import get_rag_store, Document


@tool
def search_knowledge_base(
    query: str,
    limit: int = 5
) -> str:
    """
    Search the knowledge base for relevant documents.
    
    Use this tool when you need to find information from the stored documents.
    Returns the most relevant documents based on semantic similarity.
    
    Args:
        query: The search query describing what information you need
        limit: Maximum number of results to return (default: 5)
    
    Returns:
        Formatted string with search results including content and relevance scores
    """
    rag_store = get_rag_store()
    results = rag_store.search(query=query, limit=limit)
    
    if not results:
        return "No relevant documents found in the knowledge base."
    
    output = f"Found {len(results)} relevant documents:\n\n"
    for i, result in enumerate(results, 1):
        output += f"--- Document {i} (Score: {result.score:.3f}) ---\n"
        output += f"{result.document.content}\n"
        if result.document.metadata:
            output += f"Metadata: {result.document.metadata}\n"
        output += "\n"
    
    return output


@tool
def add_to_knowledge_base(
    content: str,
    source: Optional[str] = None,
    category: Optional[str] = None
) -> str:
    """
    Add a new document to the knowledge base.
    
    Use this tool to store new information for future retrieval.
    
    Args:
        content: The text content to store
        source: Optional source of the information (e.g., URL, file name)
        category: Optional category tag for filtering
    
    Returns:
        Confirmation message with document ID
    """
    rag_store = get_rag_store()
    
    metadata = {}
    if source:
        metadata["source"] = source
    if category:
        metadata["category"] = category
    
    document = Document(content=content, metadata=metadata)
    ids = rag_store.add_documents([document])
    
    return f"Successfully added document to knowledge base with ID: {ids[0]}"


@tool
def get_knowledge_base_stats() -> str:
    """
    Get statistics about the knowledge base.
    
    Returns information about the number of stored documents.
    
    Returns:
        String with collection statistics
    """
    rag_store = get_rag_store()
    stats = rag_store.get_stats()
    
    if not stats:
        return "Knowledge base is not initialized."
    
    return (
        f"Knowledge Base Statistics:\n"
        f"- Collection: {stats['name']}\n"
        f"- Points count: {stats['points_count']}\n"
        f"- Vectors count: {stats['vectors_count']}\n"
        f"- Status: {stats['status']}"
    )


# Export all tools
RAG_TOOLS = [
    search_knowledge_base,
    add_to_knowledge_base,
    get_knowledge_base_stats
]
