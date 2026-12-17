from datetime import datetime

from src.search import search_complaints


def detect_duplicates(
    complaint_text: str,
    locality: str,
    created_at: str,
    similarity_threshold: float = 0.85,
    days_window: int = 7,
    top_k: int = 10
):
    """
    Find possible duplicate complaints using semantic
    similarity, locality and date proximity.

    Dates must use YYYY-MM-DD format.
    """

    if not locality or not locality.strip():
        raise ValueError("Locality is required.")

    query_date = datetime.strptime(created_at, "%Y-%m-%d").date()

    candidates = search_complaints(
        complaint_text,
        top_k=top_k
    )

    duplicates = []

    for complaint in candidates:

        # Locality must match
        if not complaint["locality"]:
            continue

        if complaint["locality"].strip().lower() != locality.strip().lower():
            continue

        # Similarity threshold
        score = complaint["similarity"]

        if score < similarity_threshold:
            continue

        # Date proximity
        existing_date = complaint.get("created_at")

        if not existing_date:
            continue

        existing_date = datetime.strptime(
            existing_date[:10], "%Y-%m-%d"
        ).date()

        date_difference = abs((query_date - existing_date).days)

        if date_difference > days_window:
            continue

        duplicates.append({
            **complaint,
            "date_difference": date_difference,
            "status": "Possible Duplicate"
        })

    return duplicates