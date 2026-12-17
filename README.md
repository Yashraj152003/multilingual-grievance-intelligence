# Multilingual Grievance Intelligence

### AI-powered multilingual grievance analysis using BharatGen Param 2 Embedding

## 1. Overview

Multilingual Grievance Intelligence is an intelligent grievance analysis system designed to help government departments organise and analyse citizen complaints submitted in different Indian languages.

The system uses BharatGen's Param 2 Embedding model to understand semantic similarities between complaints, even when they are written in different languages.

It acts as an intelligence layer for existing grievance management systems.

## 2. Problem Statement

Government grievance systems receive complaints in multiple Indian languages. This creates challenges for administrators:

- Similar complaints may be submitted in different languages.
- Duplicate complaints are difficult to identify.
- Complaints may be directed to the wrong department.
- Administrators need better ways to discover related grievances.

## 3. Proposed Solution

Our solution uses multilingual semantic embeddings to understand complaint meaning rather than relying only on exact keyword matching.

It provides three main capabilities:

1. **Multilingual Semantic Search:** Finds semantically related complaints across languages.
2. **Duplicate Complaint Detection:** Identifies potential duplicate complaints using semantic similarity, locality and date.
3. **Department Recommendation:** Recommends the most relevant government department based on complaint meaning.

The system retrieves and organises information. It does not generate AI-written responses.

## 4. Key Features

### Multilingual Semantic Search
- Search complaints using natural language.
- Retrieve related complaints across languages.
- Rank results using cosine similarity.

### Duplicate Complaint Detection
- Compare complaint meanings.
- Consider locality and submission date.
- Identify potential duplicate cases.

### Department Recommendation
- Compare complaint embeddings with department descriptions.
- Rank the most relevant departments.
- Display the top three recommendations.

## 5. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| Embedding Model | BharatGen Param 2 Embedding |
| API Communication | Requests |
| Similarity Calculation | NumPy |
| Data Processing | Pandas |
| Evaluation | Scikit-learn |
| Database | SQLite |
| Configuration | Python dotenv |

## 6. System Architecture

```text
             Administrator
                   |
                   v
            Streamlit UI
                   |
          Complaint Input
                   |
                   v
          Python Application
                   |
                   v
        Param 2 Embedding API
                   |
           2048-Dimensional
               Vectors
                   |
          +--------+--------+
          |        |        |
          v        v        v
        Search  Duplicate  Department
                Detection Recommendation
          |        |        |
          +--------+--------+
                   |
                   v
          Cosine Similarity
                   |
                   v
             SQLite Data
                   |
                   v
          Ranked Results
                   |
                   v
          Administrator UI
```

## 7. Embedding Model Integration

The project uses BharatGen Param 2 Embedding as its only AI model.

The model converts complaint text into 2048-dimensional vector representations.

These vectors allow the application to compare semantic meaning across supported languages.

Cosine similarity is used to rank related complaints.

No external LLM, alternative embedding model or AI reranker is used.

## 8. Evaluation Results

The system was evaluated using a controlled synthetic benchmark.

| Feature | Metric | Result |
|---|---|---:|
| Semantic Retrieval | Recall@5 | 100% |
| Semantic Retrieval | MRR | 100% |
| Duplicate Detection | Precision | 100% |
| Duplicate Detection | Recall | 100% |
| Duplicate Detection | F1-score | 100% |
| Duplicate Detection | Accuracy | 100% |
| Department Recommendation | Top-1 Accuracy | 93.33% |
| Department Recommendation | Top-3 Accuracy | 100% |

### Evaluation Dataset

- 90 synthetic multilingual complaint records.
- 30 retrieval evaluation queries.
- 60 labelled duplicate pairs.
- 30 department recommendation test samples.

**Note:** These are controlled synthetic benchmark results, not real-world government deployment results.

## 9. Installation and Setup

### Prerequisites
- Python 3.10 or above.
- BharatGen Param 2 Embedding API access.
- Git.

### Clone the repository

```bash
git clone https://github.com/Yashraj152003/multilingual-grievance-intelligence.git

cd multilingual-grievance-intelligence
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Configure environment variables

Create a `.env` file:

```env
PARAM_API_KEY=your_api_key_here
```

Never commit your actual API key to GitHub.

### Run the application

```bash
streamlit run app.py
```

## 10. Limitations

- The current benchmark uses synthetic complaint records.
- Duplicate detection depends on a configurable similarity threshold.
- Department recommendations are limited to five predefined departments.
- Real-world deployment requires validation using actual government grievance data.
- The current application is a prototype and does not integrate directly with government grievance portals.

## 11. Future Scope

- Support integration with existing government grievance platforms.
- Expand department and category coverage.
- Evaluate performance using real-world multilingual grievance datasets.
- Improve duplicate detection using historical complaint relationships.
- Add administrative analytics and grievance trend monitoring.

## 12. Dataset and Credits

The benchmark complaint records were synthetically created for project evaluation.

Public civic complaint datasets were consulted to inform the complaint categories and data structure. The records themselves are not copied from those datasets.

Reference datasets:
- Janaagraha / I Change My City complaint data.
- BBMP Grievances 2023.
- BBMP Grievances 2024.

## 13. Acknowledgement

This project was developed for BharatGen Embeddathon 2026 as part of Techfest, IIT Bombay.

The project uses BharatGen Param 2 Embedding for multilingual semantic understanding.