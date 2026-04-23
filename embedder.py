from sentence_transformers import SentenceTransformer
import numpy as np

# Load the model once when this file is imported
# "all-MiniLM-L6-v2" is lightweight, fast, and completely free
# It will auto-download (~90MB) on first run
MODEL_NAME = "all-MiniLM-L6-v2"
model = None


def load_model():
    """
    Load the embedding model.
    Called once and reused — loading takes ~3 seconds the first time.
    """
    global model
    if model is None:
        print(f"Loading embedding model '{MODEL_NAME}'... (first time may take a moment)")
        model = SentenceTransformer(MODEL_NAME)
        print("Embedding model loaded!")
    return model


def embed_text(text: str) -> list[float]:
    """
    Convert a single piece of text into a vector (list of numbers).
    This vector captures the *meaning* of the text.

    Args:
        text : any string

    Returns:
        list of floats (384 numbers for this model)
    """
    m = load_model()
    embedding = m.encode(text, convert_to_numpy=True)
    return embedding.tolist()


def embed_chunks(chunks: list[dict]) -> list[dict]:
    """
    Embed all chunks in one efficient batch.
    Much faster than embedding one by one.

    Args:
        chunks : list of { chunk_id, page_number, text, word_count }
                 from chunker.py

    Returns:
        Same list but each chunk now has an "embedding" field added
    """
    m = load_model()

    texts = [chunk["text"] for chunk in chunks]

    print(f"Embedding {len(texts)} chunks...")
    embeddings = m.encode(texts, convert_to_numpy=True, show_progress_bar=True)

    # Add embedding to each chunk
    for i, chunk in enumerate(chunks):
        chunk["embedding"] = embeddings[i].tolist()

    print("All chunks embedded!")
    return chunks


def cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    """
    Measure how similar two vectors are.
    Score of 1.0 = identical meaning, 0.0 = completely different.
    Used internally by ChromaDB — but useful to understand.
    """
    a = np.array(vec1)
    b = np.array(vec2)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# ── Quick test ──────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Testing embedder...\n")

    # Test single embedding
    vec = embed_text("What is machine learning?")
    print(f"Embedding size: {len(vec)} dimensions")
    print(f"First 5 values: {vec[:5]}\n")

    # Test similarity — related sentences should score higher
    q = embed_text("What is deep learning?")
    a1 = embed_text("Deep learning is a type of machine learning using neural networks.")
    a2 = embed_text("The weather today is sunny and warm.")

    score1 = cosine_similarity(q, a1)
    score2 = cosine_similarity(q, a2)

    print(f"Similarity (related):   {score1:.4f}  ← should be HIGH")
    print(f"Similarity (unrelated): {score2:.4f}  ← should be LOW")
