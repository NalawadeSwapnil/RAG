"""Step 2 — Clean and normalise extracted text before chunking."""

import re


def clean_text(text: str) -> str:
    """
    Remove URLs, copyright lines, excessive whitespace, and
    non-printable characters from raw extracted text.
    """
    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)
    # Remove copyright lines
    text = re.sub(r"©.*?University of Essex.*?\n", "", text)
    # Collapse multiple newlines into one
    text = re.sub(r"\n{2,}", "\n", text)
    # Collapse multiple spaces
    text = re.sub(r" {2,}", " ", text)
    # Keep only printable ASCII + common punctuation
    text = re.sub(r"[^\x20-\x7E\n]", " ", text)
    return text.strip()
