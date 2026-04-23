import fitz  # PyMuPDF
import pdfplumber
import os


def extract_text_pymupdf(pdf_path: str) -> list[dict]:
    """
    Extract text from PDF using PyMuPDF.
    Returns a list of pages, each with page number and text.
    """
    pages = []

    doc = fitz.open(pdf_path)

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")

        # Clean up the text
        text = text.strip()

        if text:  # Only add pages that have actual content
            pages.append({
                "page_number": page_num + 1,  # Human-readable (starts from 1)
                "text": text
            })

    doc.close()
    return pages


def extract_text_pdfplumber(pdf_path: str) -> list[dict]:
    """
    Fallback extractor using pdfplumber.
    Better for PDFs with tables and structured content.
    """
    pages = []

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages):
            text = page.extract_text()

            if text:
                text = text.strip()
                pages.append({
                    "page_number": page_num + 1,
                    "text": text
                })

    return pages


def extract_text(pdf_path: str) -> list[dict]:
    """
    Main extraction function.
    Tries PyMuPDF first, falls back to pdfplumber if needed.
    Returns list of { page_number, text } dicts.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found at path: {pdf_path}")

    if not pdf_path.lower().endswith(".pdf"):
        raise ValueError("File must be a .pdf")

    try:
        pages = extract_text_pymupdf(pdf_path)

        # If PyMuPDF returns very little text, try pdfplumber
        total_text = " ".join([p["text"] for p in pages])
        if len(total_text) < 100:
            print("PyMuPDF returned little text, trying pdfplumber...")
            pages = extract_text_pdfplumber(pdf_path)

    except Exception as e:
        print(f"PyMuPDF failed: {e}. Falling back to pdfplumber...")
        pages = extract_text_pdfplumber(pdf_path)

    print(f"Extracted {len(pages)} pages from '{os.path.basename(pdf_path)}'")
    return pages


def get_pdf_metadata(pdf_path: str) -> dict:
    """
    Extract basic metadata from the PDF.
    """
    doc = fitz.open(pdf_path)
    metadata = doc.metadata

    info = {
        "title": metadata.get("title", "Unknown"),
        "author": metadata.get("author", "Unknown"),
        "total_pages": len(doc),
        "filename": os.path.basename(pdf_path)
    }

    doc.close()
    return info


# ── Quick test ──────────────────────────────────────────────────────
# Run this file directly to test: python pdf_processor.py
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python pdf_processor.py <path_to_pdf>")
        print("Example: python pdf_processor.py uploads/sample.pdf")
    else:
        path = sys.argv[1]
        meta = get_pdf_metadata(path)
        print(f"\nMetadata: {meta}")

        pages = extract_text(path)
        print(f"\nFirst page preview:\n{pages[0]['text'][:300]}...")
