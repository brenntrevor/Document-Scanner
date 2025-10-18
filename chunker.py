"""
chunker.py
Splits long text into overlapping chunks that fit within the model’s context window.
Optimized for Mistral:instruct (32k token context).
"""

def chunk_text(text: str, size: int = 24000, overlap: int = 2000):
    """
    Split long text into overlapping chunks.

    Args:
        text: Full text to chunk.
        size: Maximum characters per chunk (default 24k ≈ 30k tokens total including prompt).
        overlap: Number of characters from the previous chunk to include in the next one.

    Returns:
        List[str]: Sequential text chunks, trimmed of extra whitespace.
    """
    if not text:
        return []

    text = text.replace("\r", "")
    chunks = []

    # Step through text, overlapping slightly to preserve context
    for i in range(0, len(text), size - overlap):
        chunk = text[i:i + size].strip()
        if chunk:
            chunks.append(chunk)
        if i + size >= len(text):
            break

    return chunks


def estimate_tokens(char_count: int) -> int:
    """
    Rough estimate of token count from character count.
    Useful for diagnostics or logging.
    """
    # 1 token ≈ 1.3 characters on average (English text)
    return int(char_count / 1.3)


if __name__ == "__main__":
    # Simple self-test
    sample = "This is a test sentence. " * 2000
    parts = chunk_text(sample)
    print(f"Chunks: {len(parts)}")
    for i, c in enumerate(parts, 1):
        print(f"--- Chunk {i} ({len(c)} chars, ~{estimate_tokens(len(c))} tokens) ---")
        print(c[:200], "...")