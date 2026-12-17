from src.embedding import generate_embedding

complaint = "There has been no water supply in our area for three days."

try:
    vector = generate_embedding(complaint)

    print("Embedding generated successfully.")
    print("Dimensions:", len(vector))
    print("First five values:", vector[:5])

except Exception as error:
    print("Error:", error)

    