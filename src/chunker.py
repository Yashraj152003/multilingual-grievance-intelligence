"""
Simple heading-aware chunking logic for a hackathon demo.
Input: extracted plain text from a PDF, HTML page, DOCX, or TXT file.
Output: chunks with IDs and source metadata.
Uses only the Python standard library.
"""

import re


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_heading(line: str) -> bool:
    line = line.strip()
    if not line or len(line) > 120:
        return False

    patterns = [
        r"^(chapter|section|part)\s+[\w.-]+",
        r"^\d+(?:\.\d+)*[.)]?\s+[A-Z]",
        r"^(eligibility|documents required|required documents|application process|"
        r"how to apply|fees|important dates|terms and conditions)\b",
    ]
    if any(re.match(p, line, re.IGNORECASE) for p in patterns):
        return True

    letters = re.sub(r"[^A-Za-z]", "", line)
    return len(letters) >= 4 and line.upper() == line and len(line.split()) <= 12


def split_long_paragraph(paragraph: str, max_chars: int, overlap: int) -> list[str]:
    """Split oversized paragraphs at sentence boundaries, then word boundaries."""
    sentences = re.split(r"(?<=[.!?।])\s+", paragraph)
    pieces = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        if len(sentence) > max_chars:
            words = sentence.split()
            for word in words:
                candidate = f"{current} {word}".strip()
                if len(candidate) <= max_chars:
                    current = candidate
                else:
                    if current:
                        pieces.append(current)
                    current = word
            continue

        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                pieces.append(current)
            current = sentence

    if current:
        pieces.append(current)

    # Add a small overlap between adjacent pieces.
    if overlap and len(pieces) > 1:
        output = [pieces[0]]
        for piece in pieces[1:]:
            prefix = output[-1][-overlap:].strip()
            combined = f"{prefix} {piece}".strip()
            output.append(combined[-max_chars:])
        return output

    return pieces


def chunk_text(
    text: str,
    source: str = "unknown",
    document_title: str = "",
    department: str = "",
    state: str = "",
    source_url: str = "",
    max_chars: int = 1200,
    overlap: int = 150,
) -> list[dict]:
    """
    Create heading/paragraph-aware chunks.

    max_chars and overlap are character-based settings for this demo.
    """
    if max_chars < 100:
        raise ValueError("max_chars must be at least 100")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be between 0 and max_chars - 1")

    text = clean_text(text)
    if not text:
        return []

    # Keep each heading attached to the content that follows it.
    sections = []
    current_lines = []

    for line in text.splitlines():
        if is_heading(line) and current_lines:
            section = "\n".join(current_lines).strip()
            if section:
                sections.append(section)
            current_lines = [line.strip()]
        else:
            current_lines.append(line.strip())

    if current_lines:
        section = "\n".join(current_lines).strip()
        if section:
            sections.append(section)

    # Pack paragraphs into chunks without breaking them unnecessarily.
    chunks = []
    current_chunk = ""

    for section in sections:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", section) if p.strip()]

        for paragraph in paragraphs:
            if len(paragraph) > max_chars:
                if current_chunk:
                    chunks.append(current_chunk)
                    current_chunk = ""
                chunks.extend(split_long_paragraph(paragraph, max_chars, overlap))
                continue

            candidate = f"{current_chunk}\n\n{paragraph}".strip() if current_chunk else paragraph
            if len(candidate) <= max_chars:
                current_chunk = candidate
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                current_chunk = paragraph

    if current_chunk:
        chunks.append(current_chunk)

    return [
        {
            "chunk_id": f"{source}::chunk_{index:04d}",
            "text": chunk,
            "metadata": {
                "source": source,
                "document_title": document_title,
                "department": department,
                "state": state,
                "source_url": source_url,
                "chunk_index": index,
                "total_chunks": len(chunks),
            },
        }
        for index, chunk in enumerate(chunks, start=1)
    ]


if __name__ == "__main__":
    sample = """
INCOME CERTIFICATE

Eligibility
The applicant must be a resident of the state and provide the required supporting information.

Documents Required
Proof of identity, proof of address, and income-related documents may be required. Check the official portal for the current list.

Application Process
Submit the application through the relevant official government portal. Keep the acknowledgement number for future reference.
"""
    for item in chunk_text(
        sample,
        source="income_certificate_demo",
        document_title="Income Certificate",
        department="Revenue Department",
        state="Maharashtra",
        source_url="https://example.gov.in",
        max_chars=500,
        overlap=60,
    ):
        print(f"\n--- {item['chunk_id']} ---")
        print(item["text"])
        print(item["metadata"])
