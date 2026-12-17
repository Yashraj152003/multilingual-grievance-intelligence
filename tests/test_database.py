from src.embedding import generate_embedding
from src.database import initialize_database, insert_complaint, get_all_complaints
from src.similarity import cosine_similarity

initialize_database()

text = "There has been no water supply in our area for three days."

embedding = generate_embedding(text)

insert_complaint(
    complaint_id="C001",
    complaint_text=text,
    language="English",
    department="Water Supply",
    category="Water Shortage",
    locality="Dombivli",
    embedding=embedding
)

complaints = get_all_complaints()

print("Database initialized.")
print("Total complaints:", len(complaints))
print("Stored embedding dimensions:", len(complaints[0]["embedding"]))

score = cosine_similarity(embedding, complaints[0]["embedding"])
print("Self similarity:", round(score, 4))