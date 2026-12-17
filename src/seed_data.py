import csv

from pathlib import Path

from src.embedding import generate_embedding
from src.database import (
    initialize_database,
    insert_complaint,
    get_complaint_count
)


CSV_PATH = (
    Path(__file__).resolve().parent.parent
    / "data" / "raw" / "complaints.csv"
)


def seed_database():

    initialize_database()

    with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:

            embedding = generate_embedding(
                row["complaint_text"]
            )

            insert_complaint(
                complaint_id=row["complaint_id"],
                complaint_text=row["complaint_text"],
                language=row["language"],
                embedding=embedding,
                department=row["department"],
                category=row["category"],
                locality=row["locality"],
                ward=row["ward"],
                created_at=row["created_at"],
                incident_group_id=row["incident_group_id"]
            )

            print(f"Indexed: {row['complaint_id']}")

    print("\nDatabase population completed.")
    print("Total complaints:", get_complaint_count())


if __name__ == "__main__":
    seed_database()