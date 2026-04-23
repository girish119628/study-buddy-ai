import chromadb
import os

# ChromaDB will save data locally in the vectorstore/ folder
VECTORSTORE_PATH = os.path.join(os.path.dirname(__file__), "vectorstore")
COLLECTION_NAME = "study_buddy"

client = None
collection = None


def get_collection():
    """
    Initialize ChromaDB client and collection.
    Called once and reused throughout the session.
    """
    global client, collection

    if collection is None:
        print("Connecting to ChromaDB...")
        client = chromadb.PersistentClient(path=VECTORSTORE_PATH)
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}  # Use cosine similarity for search
        )
        print(f"ChromaDB ready! Collection: '{COLLECTION_NAME}'")

    return collection


def store_chunks(chunks: list[dict], pdf_filename: str):
    """
    Store embedded chunks into ChromaDB.

    Args:
        chunks       : list of chunks WITH embeddings (from embedder.py)
        pdf_filename : name of the PDF (used to tag each chunk)
    """
    col = get_collection()

    # Prepare data for ChromaDB
    ids = []
    embeddings = []
    documents = []
    metadatas = []

    for chunk in chunks:
        # Make ID unique per PDF + chunk
        unique_id = f"{pdf_filename}__{chunk['chunk_id']}"

        ids.append(unique_id)
        embeddings.append(chunk["embedding"])
        documents.append(chunk["text"])
        metadatas.append({
            "page_number": chunk["page_number"],
            "pdf_filename": pdf_filename,
            "chunk_id": chunk["chunk_id"],
            "word_count": chunk["word_count"]
        })

    # Store in ChromaDB (upsert = insert or update if already exists)
    col.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas
    )

    print(f"Stored {len(chunks)} chunks from '{pdf_filename}' into ChromaDB")


def search_chunks(query_embedding: list[float], top_k: int = 5, pdf_filename: str = None) -> list[dict]:
    """
    Search ChromaDB for the most relevant chunks to a query.

    Args:
        query_embedding : the embedded version of the user's question
        top_k           : how many top results to return (default 5)
        pdf_filename    : optional filter — search only within a specific PDF

    Returns:
        list of {
            text        : the chunk content
            page_number : which page it came from
            pdf_filename: which PDF it came from
            score       : relevance score (lower = more relevant for cosine)
        }
    """
    col = get_collection()

    # Optional filter to search within a specific PDF only
    where_filter = {"pdf_filename": pdf_filename} if pdf_filename else None

    results = col.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where_filter,
        include=["documents", "metadatas", "distances"]
    )

    # Format results cleanly
    chunks = []
    for i in range(len(results["documents"][0])):
        chunks.append({
            "text": results["documents"][0][i],
            "page_number": results["metadatas"][0][i]["page_number"],
            "pdf_filename": results["metadatas"][0][i]["pdf_filename"],
            "score": round(results["distances"][0][i], 4)
        })

    return chunks


def delete_pdf_chunks(pdf_filename: str):
    """
    Remove all chunks belonging to a specific PDF.
    Useful when a user uploads a new PDF.
    """
    col = get_collection()

    col.delete(where={"pdf_filename": pdf_filename})
    print(f"Deleted all chunks for '{pdf_filename}'")


def get_stored_pdfs() -> list[str]:
    """
    Returns a list of all PDF filenames currently stored.
    """
    col = get_collection()
    results = col.get(include=["metadatas"])

    pdfs = set()
    for meta in results["metadatas"]:
        pdfs.add(meta["pdf_filename"])

    return list(pdfs)


def clear_all():
    """
    Wipe everything from the vector store.
    Use with caution — only for resetting during development.
    """
    global client, collection
    if client:
        client.delete_collection(COLLECTION_NAME)
        collection = None
        print("Vector store cleared!")


# ── Quick test ──────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Testing vectorstore...\n")

    # Simulate storing 3 fake chunks
    fake_chunks = [
        {
            "chunk_id": "page_1_chunk_1",
            "page_number": 1,
            "text": "Deep learning is a subset of machine learning using neural networks.",
            "word_count": 12,
            "embedding": [0.1] * 384  # Fake embedding for testing
        },
        {
            "chunk_id": "page_2_chunk_1",
            "page_number": 2,
            "text": "Python is a popular programming language for data science.",
            "word_count": 10,
            "embedding": [0.2] * 384
        },
        {
            "chunk_id": "page_3_chunk_1",
            "page_number": 3,
            "text": "Photosynthesis is the process by which plants make food from sunlight.",
            "word_count": 12,
            "embedding": [0.3] * 384
        }
    ]

    store_chunks(fake_chunks, "test_document.pdf")

    stored = get_stored_pdfs()
    print(f"\nStored PDFs: {stored}")

    # Search with a fake query embedding
    results = search_chunks([0.1] * 384, top_k=2, pdf_filename="test_document.pdf")
    print(f"\nSearch results:")
    for r in results:
        print(f"  Page {r['page_number']}: {r['text'][:60]}... (score: {r['score']})")

    # Cleanup test data
    delete_pdf_chunks("test_document.pdf")
    print("\nTest complete!")
