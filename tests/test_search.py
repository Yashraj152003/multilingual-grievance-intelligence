from src.database import initialize_database, insert_complaint
from src.search import search_complaints

initialize_database()

# Insert sample complaints
samples = [
    {
        "id": "C001",
        "text": "There has been no water supply in our area for three days.",
        "language": "English",
        "department": "Water Supply",
        "locality": "Dombivli"
    },
    {
        "id": "C002",
        "text": "Streetlights have not been working in our locality.",
        "language": "English",
        "department": "Electricity",
        "locality": "Thane"
    },
    {
        "id": "C003",
        "text": "Garbage has not been collected for several days.",
        "language": "English",
        "department": "Sanitation",
        "locality": "Kalyan"
    }
]

for sample in samples:
    from src.embedding import generate_embedding

    embedding = generate_embedding(sample["text"])

    insert_complaint(
        complaint_id=sample["id"],
        complaint_text=sample["text"],
        language=sample["language"],
        department=sample["department"],
        locality=sample["locality"],
        embedding=embedding
    )

# Search
query = "There is no water coming from the municipal supply."

results = search_complaints(query, top_k=5)

print("\n--- Search Results ---")

for result in results:
    print("\nComplaint:", result["complaint_text"])
    print("Department:", result["department"])
    print("Locality:", result["locality"])
    print("Similarity:", round(result["similarity"], 4))