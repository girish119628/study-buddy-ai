def chunk_pages(pages: list[dict], chunk_size: int = 500, overlap: int = 50) -> list[dict]:
    """
    Takes extracted pages and splits them into smaller chunks.

    Why chunking?
    - LLMs have a token/context limit
    - Smaller chunks = more precise answers
    - Overlap ensures we don't lose meaning at chunk boundaries

    Args:
        pages      : list of { page_number, text } from pdf_processor.py
        chunk_size : max number of words per chunk (default 500)
        overlap    : number of words to repeat between chunks (default 50)

    Returns:
        list of {
            chunk_id    : unique ID like "page_3_chunk_2"
            page_number : which page this came from
            text        : the chunk text
            word_count  : how many words in this chunk
        }
    """
    all_chunks = []

    for page in pages:
        page_number = page["page_number"]
        text = page["text"]

        # Split text into words
        words = text.split()

        # If the page is short enough, treat it as one chunk
        if len(words) <= chunk_size:
            all_chunks.append({
                "chunk_id": f"page_{page_number}_chunk_1",
                "page_number": page_number,
                "text": " ".join(words),
                "word_count": len(words)
            })
            continue

        # Otherwise split into overlapping chunks
        chunk_index = 1
        start = 0

        while start < len(words):
            end = start + chunk_size
            chunk_words = words[start:end]

            all_chunks.append({
                "chunk_id": f"page_{page_number}_chunk_{chunk_index}",
                "page_number": page_number,
                "text": " ".join(chunk_words),
                "word_count": len(chunk_words)
            })

            chunk_index += 1
            # Move forward by (chunk_size - overlap) to create overlap
            start += chunk_size - overlap

            # Stop if only a tiny leftover remains (avoid noise)
            if start < len(words) and len(words) - start < 30:
                break

    print(f"Created {len(all_chunks)} chunks from {len(pages)} pages")
    return all_chunks


def chunk_stats(chunks: list[dict]) -> dict:
    """
    Returns simple stats about the chunks created.
    Useful for debugging.
    """
    if not chunks:
        return {}

    word_counts = [c["word_count"] for c in chunks]

    return {
        "total_chunks": len(chunks),
        "avg_words_per_chunk": round(sum(word_counts) / len(word_counts)),
        "min_words": min(word_counts),
        "max_words": max(word_counts),
    }


# ── Quick test ──────────────────────────────────────────────────────
if __name__ == "__main__":
    # Simulate 2 pages of text for testing
    sample_pages = [
        {
            "page_number": 1,
            "text": "Artificial intelligence is the simulation of human intelligence. " * 60
        },
        {
            "page_number": 2,
            "text": "Machine learning is a subset of AI that learns from data. " * 40
        }
    ]

    chunks = chunk_pages(sample_pages)
    stats = chunk_stats(chunks)

    print(f"\nStats: {stats}")
    print(f"\nFirst chunk preview:\n{chunks[0]['text'][:200]}...")
    print(f"\nChunk ID: {chunks[0]['chunk_id']}, Page: {chunks[0]['page_number']}")
