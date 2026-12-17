import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embedding import generate_embedding
from src.database import get_all_complaints
from src.similarity import cosine_similarity


BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
RESULTS.mkdir(exist_ok=True)

THRESHOLD = 0.85
DATE_WINDOW = 7

cache = {}


# --------------------------------------------------
# Utilities
# --------------------------------------------------

def get_column(df, *names):
    """Find a column using possible column-name variations."""

    columns = {
        str(col).strip().lower().replace(" ", "_"): col
        for col in df.columns
    }

    for name in names:
        key = name.strip().lower().replace(" ", "_")
        if key in columns:
            return columns[key]

    raise ValueError(
        f"Column not found. Expected one of {names}. "
        f"Available columns: {list(df.columns)}"
    )


def embed(text):
    text = str(text).strip()

    if not text:
        raise ValueError("Empty text found in evaluation dataset.")

    if text not in cache:
        cache[text] = np.asarray(
            generate_embedding(text),
            dtype=np.float32
        )

    return cache[text]


def similarity(a, b):
    return float(
        cosine_similarity(
            np.asarray(a, dtype=np.float32),
            np.asarray(b, dtype=np.float32)
        )
    )


def save_results(filename, rows):
    pd.DataFrame(rows).to_csv(
        RESULTS / filename,
        index=False
    )


# --------------------------------------------------
# 1. Semantic Retrieval Evaluation
# --------------------------------------------------

def evaluate_retrieval(complaints):

    print("\nEvaluating semantic retrieval...")

    df = pd.read_csv(BASE / "retrieval_queries.csv")

    query_col = get_column(df, "query_text", "query", "complaint_text")
    language_col = get_column(df, "language", "query_language")
    group_col = get_column(
        df,
        "expected_incident_group",
        "expected_incident_group_id",
        "incident_group_id",
        "expected_group_id",
        "expected_group",
        "incident_group"
    )

    recalls = []
    reciprocal_ranks = []
    rows = []

    for _, query in df.iterrows():

        query_text = str(query[query_col]).strip()
        query_language = str(query[language_col]).strip()
        expected_group = str(query[group_col]).strip()

        query_vector = embed(query_text)

        # Exclude same-language records to measure
        # cross-language retrieval.

        candidates = [
            c for c in complaints
            if str(c.get("language", "")).strip().lower()
            != query_language.lower()
        ]

        ranked = sorted(
            candidates,
            key=lambda c: similarity(
                query_vector,
                c["embedding"]
            ),
            reverse=True
        )

        relevant_ids = {
            str(c["complaint_id"])
            for c in candidates
            if str(c.get("incident_group_id", "")).strip()
            == expected_group
        }

        if not relevant_ids:
            print(
                f"Warning: No relevant cross-language records "
                f"for group {expected_group}"
            )
            continue

        top5 = ranked[:5]

        retrieved_ids = {
            str(c["complaint_id"])
            for c in top5
        }

        recall = len(
            relevant_ids.intersection(retrieved_ids)
        ) / len(relevant_ids)

        rank = next(
            (
                i for i, c in enumerate(ranked, start=1)
                if str(c["complaint_id"]) in relevant_ids
            ),
            None
        )

        mrr = 1 / rank if rank else 0

        recalls.append(recall)
        reciprocal_ranks.append(mrr)

        rows.append({
            "query": query_text,
            "language": query_language,
            "expected_group": expected_group,
            "recall_at_5": round(recall, 4),
            "reciprocal_rank": round(mrr, 4),
        })

    save_results("retrieval_results.csv", rows)

    return {
        "recall_at_5": round(float(np.mean(recalls)), 4) if recalls else 0,
        "mrr": round(float(np.mean(reciprocal_ranks)), 4) if reciprocal_ranks else 0,
        "evaluated_queries": len(rows),
    }


# --------------------------------------------------
# 2. Duplicate Detection Evaluation
# --------------------------------------------------

def evaluate_duplicates():

    print("\nEvaluating duplicate detection...")

    df = pd.read_csv(BASE / "duplicate_pairs.csv")

    text_a_col = get_column(df, "complaint_text_a", "text_a", "complaint_a")
    text_b_col = get_column(df, "complaint_text_b", "text_b", "complaint_b")
    actual_col = get_column(
        df,
        "same_incident",
        "ground_truth",
        "is_duplicate",
        "duplicate"
    )

    locality_a_col = get_column(df, "locality_a")
    locality_b_col = get_column(df, "locality_b")

    date_a_col = get_column(df, "date_a")
    date_b_col = get_column(df, "date_b")

    actual = []
    predicted = []
    rows = []

    for _, pair in df.iterrows():

        text_a = str(pair[text_a_col]).strip()
        text_b = str(pair[text_b_col]).strip()

        score = similarity(
            embed(text_a),
            embed(text_b)
        )

        locality_a = str(pair[locality_a_col]).strip().lower()
        locality_b = str(pair[locality_b_col]).strip().lower()

        date_a = pd.to_datetime(pair[date_a_col], errors="coerce")
        date_b = pd.to_datetime(pair[date_b_col], errors="coerce")

        same_locality = (
            locality_a == locality_b and locality_a != ""
        )

        within_window = (
            pd.notna(date_a)
            and pd.notna(date_b)
            and abs((date_a - date_b).days) <= DATE_WINDOW
        )

        prediction = (
            score >= THRESHOLD
            and same_locality
            and within_window
        )

        truth = int(
            str(pair[actual_col]).strip().lower()
            in ("true", "1", "yes")
        )

        actual.append(truth)
        predicted.append(int(prediction))

        rows.append({
            "text_a": text_a,
            "text_b": text_b,
            "actual": truth,
            "predicted": int(prediction),
            "similarity": round(score, 4),
        })

    save_results("duplicate_results.csv", rows)

    return {
        "precision": round(
            precision_score(actual, predicted, zero_division=0), 4
        ),
        "recall": round(
            recall_score(actual, predicted, zero_division=0), 4
        ),
        "f1_score": round(
            f1_score(actual, predicted, zero_division=0), 4
        ),
        "accuracy": round(
            accuracy_score(actual, predicted), 4
        ),
        "threshold": THRESHOLD,
        "evaluated_pairs": len(actual),
    }


# --------------------------------------------------
# 3. Department Recommendation Evaluation
# --------------------------------------------------

def evaluate_departments():

    print("\nEvaluating department recommendation...")

    df = pd.read_csv(BASE / "department_test.csv")

    text_col = get_column(
        df, "complaint_text", "text", "query_text"
    )

    expected_col = get_column(
        df, "expected_department", "department", "actual_department"
    )

    descriptions = {
        "Water Supply": "Water shortage, low water pressure, contaminated water and pipeline leakage.",
        "Road Maintenance": "Road damage, potholes and broken footpaths.",
        "Sanitation": "Garbage collection, waste disposal and dirty public areas.",
        "Electricity": "Power cuts, streetlight failures and electrical faults.",
        "Drainage": "Blocked drains, sewage leakage and waterlogging.",
    }

    department_vectors = {
        name: embed(description)
        for name, description in descriptions.items()
    }

    actual = []
    predicted = []
    top3_correct = []
    rows = []

    for _, item in df.iterrows():

        text = str(item[text_col]).strip()
        expected = str(item[expected_col]).strip()

        vector = embed(text)

        ranked = sorted(
            descriptions.keys(),
            key=lambda name: similarity(
                vector,
                department_vectors[name]
            ),
            reverse=True
        )

        prediction = ranked[0]

        actual.append(expected)
        predicted.append(prediction)
        top3_correct.append(expected in ranked[:3])

        rows.append({
            "complaint": text,
            "actual_department": expected,
            "predicted_department": prediction,
            "top3_departments": ", ".join(ranked[:3]),
        })

    save_results("department_results.csv", rows)

    return {
        "top1_accuracy": round(
            accuracy_score(actual, predicted), 4
        ),
        "top3_accuracy": round(
            float(np.mean(top3_correct)), 4
        ),
        "evaluated_samples": len(actual),
    }


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print("\nMULTILINGUAL GRIEVANCE INTELLIGENCE")
    print("Starting evaluation...\n")

    complaints = get_all_complaints()

    if not complaints:
        print("Database is empty.")
        return

    # Reuse embeddings already stored in SQLite.
    for complaint in complaints:
        cache[complaint["complaint_text"]] = np.asarray(
            complaint["embedding"],
            dtype=np.float32
        )

    print(f"Database complaints: {len(complaints)}")

    results = {
        "retrieval": evaluate_retrieval(complaints),
        "duplicate_detection": evaluate_duplicates(),
        "department_recommendation": evaluate_departments(),
    }

    with open(
        RESULTS / "evaluation_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4)

    print("\n========== FINAL RESULTS ==========")
    print(json.dumps(results, indent=4))
    print("\nAll results saved in evaluation/results/")


if __name__ == "__main__":
    main()