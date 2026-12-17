import numpy as np


def cosine_similarity(vector_a, vector_b):
    """
    Calculate cosine similarity between two embedding vectors.
    """

    a = np.asarray(vector_a, dtype=np.float64)
    b = np.asarray(vector_b, dtype=np.float64)

    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Embeddings must be one-dimensional.")

    if a.shape != b.shape:
        raise ValueError("Embedding dimensions must match.")

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        raise ValueError("Zero vectors cannot be compared.")

    return float(np.dot(a, b) / (norm_a * norm_b))


def rank_by_similarity(query_embedding, complaints):
    """
    Rank complaints by similarity to a query embedding.
    """

    results = []

    for complaint in complaints:
        score = cosine_similarity(
            query_embedding,
            complaint["embedding"]
        )
        
        results.append({
            "complaint_id": complaint["complaint_id"],
            "complaint_text": complaint["complaint_text"],
            "language": complaint["language"],
            "department": complaint["department"],
            "category": complaint["category"],
            "locality": complaint["locality"],
            "ward": complaint["ward"],
            "created_at": complaint["created_at"],
            "incident_group_id": complaint["incident_group_id"],
            "similarity": score
        })

    return sorted(
        results,
        key=lambda item: item["similarity"],
        reverse=True
    )