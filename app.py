import streamlit as st
import pandas as pd

from src.database import initialize_database, get_complaint_count
from src.search import search_complaints
from src.duplicate_detection import detect_duplicates
from src.department_recommendation import recommend_department


st.set_page_config(
    page_title="Multilingual Grievance Intelligence",
    page_icon="🏛️",
    layout="wide"
)

initialize_database()

st.title("Multilingual Grievance Intelligence")
st.caption(
    "Cross-language complaint retrieval, duplicate detection "
    "and department recommendation powered by BharatGen Param 2."
)

# Sidebar
st.sidebar.title("System Overview")
st.sidebar.metric("Indexed Complaints", get_complaint_count())
st.sidebar.info("Embedding Model: BharatGen Param 2")

# Main sections
tab1, tab2, tab3 = st.tabs([
    "Semantic Search",
    "Duplicate Detection",
    "Department Recommendation"
])


# --------------------------------------------------
# TAB 1: SEMANTIC SEARCH
# --------------------------------------------------

with tab1:
    st.header("Complaint Semantic Search")

    query = st.text_area(
        "Enter complaint",
        placeholder="आमच्या भागात गेल्या तीन दिवसांपासून पाणी येत नाही."
    )

    top_k = st.slider("Number of results", 1, 10, 5)

    if st.button("Search Complaints", key="search"):
        if not query.strip():
            st.warning("Please enter a complaint.")
        else:
            try:
                with st.spinner("Searching complaints..."):
                    results = search_complaints(query, top_k)

                if not results:
                    st.info("No complaints found in the database.")
                else:
                    for index, result in enumerate(results, 1):
                        with st.container(border=True):
                            st.subheader(
                                f"{index}. {result['complaint_id']}"
                            )
                            st.write(result["complaint_text"])

                            col1, col2, col3 = st.columns(3)

                            col1.metric(
                                "Similarity",
                                f"{result['similarity']:.4f}"
                            )
                            col2.write(
                                f"**Language:** {result['language']}"
                            )
                            col3.write(
                                f"**Department:** "
                                f"{result['department'] or 'Unknown'}"
                            )

                            st.caption(
                                f"Locality: {result['locality'] or 'Unknown'}"
                            )

            except Exception as error:
                st.error(f"Search failed: {error}")


# --------------------------------------------------
# TAB 2: DUPLICATE DETECTION
# --------------------------------------------------

with tab2:
    st.header("Possible Duplicate Detection")

    duplicate_text = st.text_area(
        "Enter new complaint",
        key="duplicate_text"
    )

    col1, col2 = st.columns(2)

    with col1:
        locality = st.text_input("Locality")

    with col2:
        complaint_date = st.date_input("Complaint date")

    if st.button("Detect Duplicates"):
        if not duplicate_text.strip() or not locality.strip():
            st.warning("Enter complaint text and locality.")
        else:
            try:
                with st.spinner("Checking possible duplicates..."):
                    results = detect_duplicates(
                        complaint_text=duplicate_text,
                        locality=locality,
                        created_at=complaint_date.strftime("%Y-%m-%d")
                    )

                if not results:
                    st.success("No possible duplicates found.")
                else:
                    st.warning(
                        f"Found {len(results)} possible duplicate candidates."
                    )

                    for result in results:
                        with st.container(border=True):
                            st.write(result["complaint_text"])
                            st.metric(
                                "Similarity",
                                f"{result['similarity']:.4f}"
                            )
                            st.write(
                                f"Locality: {result['locality']}"
                            )
                            st.write(
                                f"Date difference: "
                                f"{result['date_difference']} days"
                            )

            except Exception as error:
                st.error(f"Duplicate detection failed: {error}")


# --------------------------------------------------
# TAB 3: DEPARTMENT RECOMMENDATION
# --------------------------------------------------

with tab3:
    st.header("Department Recommendation")

    department_text = st.text_area(
        "Enter complaint",
        key="department_text"
    )

    if st.button("Recommend Department"):
        if not department_text.strip():
            st.warning("Please enter a complaint.")
        else:
            try:
                with st.spinner("Analysing complaint..."):
                    results = recommend_department(department_text)

                st.subheader("Recommended Departments")

                for index, result in enumerate(results, 1):
                    st.write(
                        f"**{index}. {result['department']}**"
                    )
                    st.progress(
                        min(max(result["similarity"], 0.0), 1.0)
                    )
                    st.caption(
                        f"Cosine similarity: {result['similarity']:.4f}"
                    )

                st.info(
                    "Recommendations are decision-support suggestions "
                    "and require administrative review."
                )

            except Exception as error:
                st.error(f"Recommendation failed: {error}")


st.divider()

st.caption(
    "Powered by BharatGen Param 2 Embedding | "
    "Multilingual Grievance Intelligence | Embeddathon 2026"
)