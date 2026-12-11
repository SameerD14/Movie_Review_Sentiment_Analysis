
import re


def clean_text(text):
    """Clean movie review text before prediction."""

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Convert to lowercase
    text = text.lower()

    # Remove special characters
    text = re.sub(r"[^\w\s']", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text
