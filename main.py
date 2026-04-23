from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import shutil
import os
import traceback
from dotenv import load_dotenv
from rag_pipeline import ingest_pdf, ask, get_quiz, simplify, list_pdfs, remove_pdf

load_dotenv()

app = FastAPI(title="AI Study Buddy API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


class QuestionRequest(BaseModel):
    question: str
    pdf_filename: str = None

class QuizRequest(BaseModel):
    pdf_filename: str
    topic: str = None
    num_questions: int = 5
    difficulty: str = "medium"

class SimplifyRequest(BaseModel):
    text: str


@app.get("/")
def root():
    return {"message": "AI Study Buddy API is running!", "status": "ok"}

@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")
    save_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(save_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    try:
        result = ingest_pdf(save_path)
        return {"success": True, "message": f"PDF processed!", "filename": result["filename"],
                "total_pages": result["total_pages"], "total_chunks": result["total_chunks"]}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ask")
async def ask_question(request: QuestionRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        result = ask(request.question, request.pdf_filename)
        return {"success": True, "question": request.question,
                "answer": result["answer"], "page_references": result["page_references"]}
    except Exception as e:
        traceback.print_exc()  # ← This will now print the FULL error
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/quiz")
async def generate_quiz_route(request: QuizRequest):
    try:
        result = get_quiz(request.pdf_filename, request.topic, request.num_questions, request.difficulty)
        return {"success": True, "questions": result["questions"],
                "total_questions": len(result["questions"])}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/simplify")
async def simplify_route(request: SimplifyRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    try:
        result = simplify(request.text)
        return {"success": True, "original": request.text,
                "simplified": result["simplified"], "analogy": result["analogy"]}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/pdfs")
def get_pdfs():
    pdfs = list_pdfs()
    return {"success": True, "pdfs": pdfs, "count": len(pdfs)}


@app.delete("/pdf/{filename}")
def delete_pdf(filename: str):
    try:
        remove_pdf(filename)
        file_path = os.path.join(UPLOAD_DIR, filename)
        if os.path.exists(file_path):
            os.remove(file_path)
        return {"success": True, "message": f"'{filename}' removed."}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))
    print(f"\nStarting AI Study Buddy API...")
    print(f"Server running at: http://localhost:{port}")
    print(f"API docs at:       http://localhost:{port}/docs\n")
    uvicorn.run("main:app", host=host, port=port, reload=True)
