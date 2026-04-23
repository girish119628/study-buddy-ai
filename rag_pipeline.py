import os
from pdf_processor import extract_text, get_pdf_metadata
from utils.chunker import chunk_pages, chunk_stats
from embedder import embed_chunks, embed_text
from vectorstore_manager import store_chunks, search_chunks, delete_pdf_chunks, get_stored_pdfs
from gemini_client import answer_question, generate_quiz, simplify_concept


# ── 1. INGEST PDF ─────────────────────────────────────────────────────────────
def ingest_pdf(pdf_path: str) -> dict:
    """
    Full pipeline to process and store a PDF.
    This is called when a user uploads a PDF.

    Steps:
        1. Extract text page by page
        2. Split into overlapping chunks
        3. Embed each chunk into a vector
        4. Store everything in ChromaDB

    Returns:
        { filename, total_pages, total_chunks, metadata }
    """
    print(f"\n{'='*50}")
    print(f"Ingesting PDF: {os.path.basename(pdf_path)}")
    print(f"{'='*50}")

    # Step 1 — Extract text
    pages = extract_text(pdf_path)
    metadata = get_pdf_metadata(pdf_path)

    # Step 2 — Chunk
    chunks = chunk_pages(pages, chunk_size=500, overlap=50)
    stats = chunk_stats(chunks)
    print(f"Chunk stats: {stats}")

    # Step 3 — Embed
    chunks = embed_chunks(chunks)

    # Step 4 — Store
    filename = os.path.basename(pdf_path)
    store_chunks(chunks, filename)

    print(f"\nPDF '{filename}' ingested successfully!")
    print(f"{'='*50}\n")

    return {
        "filename": filename,
        "total_pages": metadata["total_pages"],
        "total_chunks": len(chunks),
        "metadata": metadata
    }


# ── 2. ASK A QUESTION ─────────────────────────────────────────────────────────
def ask(question: str, pdf_filename: str = None) -> dict:
    """
    Answer a student's question using the uploaded PDF.

    Steps:
        1. Embed the question
        2. Search ChromaDB for relevant chunks
        3. Send chunks + question to Gemini
        4. Return the answer with page references

    Args:
        question     : the student's question in plain English
        pdf_filename : optional — search within a specific PDF only

    Returns:
        { answer, page_references, source_chunks }
    """
    print(f"\nQuestion: {question}")

    # Step 1 — Embed the question
    query_embedding = embed_text(question)

    # Step 2 — Find relevant chunks
    relevant_chunks = search_chunks(
        query_embedding,
        top_k=5,
        pdf_filename=pdf_filename
    )

    if not relevant_chunks:
        return {
            "answer": "No relevant content found. Please make sure a PDF has been uploaded.",
            "page_references": [],
            "source_chunks": [],
            "from_pdf": False
        }

    # Step 3 — Generate answer with Gemini
    result = answer_question(question, relevant_chunks)

    print(f"Answer generated! Referenced pages: {result['page_references']}")

    return {
        "answer": result["answer"],
        "page_references": result["page_references"],
        "source_chunks": [
            {"text": c["text"][:200], "page_number": c["page_number"]}
            for c in relevant_chunks
        ],
        "from_pdf": len(result["page_references"]) > 0
    }


# ── 3. GENERATE QUIZ ──────────────────────────────────────────────────────────
def get_quiz(pdf_filename: str, topic: str = None, num_questions: int = 5, difficulty: str = "medium") -> dict:
    """
    Generate a quiz from the uploaded PDF.

    Args:
        pdf_filename  : which PDF to generate quiz from
        topic         : optional — focus quiz on a specific topic
        num_questions : how many questions (default 5)
        difficulty    : "easy", "medium", or "hard"

    Returns:
        { questions: [ { question, options, correct_answer, explanation, page_number } ] }
    """
    print(f"\nGenerating {num_questions} {difficulty} questions...")

    # Use topic as query if provided, otherwise use a general query
    query = topic if topic else "key concepts and important definitions"
    query_embedding = embed_text(query)

    # Get more chunks for quiz generation (need broader coverage)
    chunks = search_chunks(
        query_embedding,
        top_k=10,
        pdf_filename=pdf_filename
    )

    if not chunks:
        return {"questions": [], "error": "No content found. Please upload a PDF first."}

    result = generate_quiz(chunks, num_questions=num_questions, difficulty=difficulty)
    print(f"Generated {len(result['questions'])} questions!")

    return result


# ── 4. SIMPLIFY CONCEPT ───────────────────────────────────────────────────────
def simplify(text: str) -> dict:
    """
    Simplify a complex paragraph from the PDF.

    Args:
        text : the selected complex text from the PDF

    Returns:
        { simplified, analogy }
    """
    print("\nSimplifying concept...")
    result = simplify_concept(text)
    print("Done!")
    return result


# ── 5. UTILITIES ──────────────────────────────────────────────────────────────
def list_pdfs() -> list[str]:
    """Return all PDFs currently stored in the vector store."""
    return get_stored_pdfs()


def remove_pdf(pdf_filename: str):
    """Remove a PDF and all its chunks from the vector store."""
    delete_pdf_chunks(pdf_filename)
    print(f"Removed '{pdf_filename}' from the system.")


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("RAG Pipeline ready!")
    print("\nAvailable functions:")
    print("  ingest_pdf(pdf_path)                          — upload & process a PDF")
    print("  ask(question, pdf_filename)                   — ask a question")
    print("  get_quiz(pdf_filename, topic, n, difficulty)  — generate quiz")
    print("  simplify(text)                                — simplify a concept")
    print("  list_pdfs()                                   — see uploaded PDFs")
    print("  remove_pdf(filename)                          — delete a PDF")

    stored = list_pdfs()
    print(f"\nCurrently stored PDFs: {stored if stored else 'None yet'}")
