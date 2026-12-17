from src.duplicate_detection import detect_duplicates
from src.department_recommendation import recommend_department


# Department recommendation
complaint = "There has been no water supply in our area for three days."

print("\n--- Department Recommendations ---")

recommendations = recommend_department(complaint)

for result in recommendations:
    print(
        result["department"],
        round(result["similarity"], 4)
    )


# Duplicate detection
print("\n--- Duplicate Detection ---")

duplicates = detect_duplicates(
    complaint_text=complaint,
    locality="Dombivli",
    created_at="2026-12-17"
)

for duplicate in duplicates:
    print(duplicate)