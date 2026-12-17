
from src.embedding import generate_embedding
from src.database import get_all_complaints
from src.similarity import rank_by_similarity


def search_complaints(query: str, top_k: int = 5):
    """
    Search existing complaints using semantic similarity.

    Args:
        query: New complaint text.
        top_k: Maximum number of results.

    Returns:
        Ranked list of matching complaints.
    """

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if top_k < 1:
        raise ValueError("top_k must be greater than zero.")

    complaints = get_all_complaints()

    if not complaints:
        return []
    
    query_embedding = generate_embedding(query)

    results = rank_by_similarity(
        query_embedding,
        complaints
    )

    return results[:top_k]