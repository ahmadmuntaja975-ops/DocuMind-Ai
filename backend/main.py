
from pathlib import Path
from uuid import uuid4

import requests

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException
)

from fastapi.staticfiles import StaticFiles

from pydantic import BaseModel, Field

from backend.rag_engine import RAGEngine


BASE_DIR = Path(__file__).resolve().parent.parent

DOCUMENT_DIR = BASE_DIR / "documents"

FRONTEND_DIR = BASE_DIR / "frontend"

DOCUMENT_DIR.mkdir(exist_ok=True)


app = FastAPI(

    title="DocuMind AI",

    description=(
        "Local AI Document Question Answering System"
    ),

    version="1.0.0"

)


engine = RAGEngine()

MAX_FILE_SIZE = 10 * 1024 * 1024


class QuestionRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000
    )


@app.get("/api/health")
def health():

    try:

        response = requests.get(
            "http://localhost:11434/api/tags",
            timeout=5
        )

        response.raise_for_status()

        models = [
            model["name"]
            for model in response.json().get("models", [])
        ]

        ready = (
            engine.model_name in models
            and any(
                name.split(":")[0] == engine.embedding_model
                for name in models
            )
        )

        return {

            "status": "online",

            "ollama": "connected",

            "models_ready": ready,

            "models": models

        }

    except requests.RequestException:

        return {

            "status": "online",

            "ollama": "disconnected",

            "models_ready": False

        }


@app.post("/api/upload")
def upload_document(file: UploadFile = File(...)):

    filename = Path(file.filename or "").name

    extension = Path(filename).suffix.lower()

    if extension not in {".pdf", ".txt", ".docx"}:

        raise HTTPException(

            status_code=400,

            detail="Unsupported file format."

        )

    content = file.file.read(MAX_FILE_SIZE + 1)

    if len(content) > MAX_FILE_SIZE:

        raise HTTPException(

            status_code=413,

            detail="Maximum file size is 10 MB."

        )

    upload_folder = DOCUMENT_DIR / uuid4().hex

    upload_folder.mkdir()

    file_path = upload_folder / filename

    try:

        file_path.write_bytes(content)

        total_chunks = engine.add_document(file_path)

        return {

            "message": "Document processed successfully.",

            "filename": filename,

            "chunks": total_chunks

        }

    except requests.RequestException:

        raise HTTPException(

            status_code=503,

            detail=(
                "Embedding model unavailable. "
                "Check Ollama and nomic-embed-text."
            )

        )

    except Exception as error:

        raise HTTPException(

            status_code=400,

            detail=str(error)

        )

    finally:

        file_path.unlink(missing_ok=True)

        upload_folder.rmdir()


@app.post("/api/ask")
def ask_question(data: QuestionRequest):

    question = data.question.strip()

    if not question:

        raise HTTPException(

            status_code=400,

            detail="Please enter a question."

        )

    if engine.get_stats()["chunks"] == 0:

        raise HTTPException(

            status_code=400,

            detail="Upload a document first."

        )

    try:

        return engine.answer_question(question)

    except requests.RequestException:

        raise HTTPException(

            status_code=503,

            detail=(
                "Local AI unavailable. "
                "Make sure Ollama is running."
            )

        )


@app.get("/api/stats")
def statistics():

    return engine.get_stats()


@app.post("/api/reset")
def reset_documents():

    engine.reset()

    return {

        "message": "Document session cleared."

    }


app.mount(

    "/",

    StaticFiles(
        directory=str(FRONTEND_DIR),
        html=True
    ),

    name="frontend"

)
