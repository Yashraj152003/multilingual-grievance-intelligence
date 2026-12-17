from functools import lru_cache

from src.embedding import generate_embedding
from src.similarity import cosine_similarity


DEPARTMENT_DESCRIPTIONS = {
    "Water Supply": (
        "Water shortage, irregular municipal water supply, "
        "water pipeline leakage and contaminated drinking water."
    ),

    "Road Maintenance": (
        "Road damage, potholes, broken roads, damaged footpaths "
        "and road maintenance problems."
    ),

    "Sanitation": (
        "Garbage collection problems, overflowing dustbins, "
        "illegal waste dumping and unclean public areas."
    ),

    "Electricity": (
        "Streetlight failures, power interruptions, damaged "
        "electricity infrastructure and electrical supply problems."
    ),

    "Drainage": (
        "Blocked drainage systems, overflowing drains, "
        "sewage problems and rainwater waterlogging."
    )
}


@lru_cache(maxsize=1)
def get_department_embeddings():
    """
    Generate and cache department reference embeddings.
    """

    embeddings = {}

    for department, description in DEPARTMENT_DESCRIPTIONS.items():
        embeddings[department] = generate_embedding(description)

    return embeddings


def recommend_department(complaint_text: str, top_k: int = 3):
    """
    Recommend departments based on semantic similarity.
    """

    if not complaint_text or not complaint_text.strip():
        raise ValueError("Complaint text cannot be empty.")

    if top_k < 1:
        raise ValueError("top_k must be greater than zero.")

    complaint_embedding = generate_embedding(complaint_text)

    department_embeddings = get_department_embeddings()

    results = []

    for department, embedding in department_embeddings.items():

        score = cosine_similarity(
            complaint_embedding,
            embedding
        )

        results.append({
            "department": department,
            "similarity": score
        })

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return results[:top_k]