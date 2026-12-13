
import json
import shutil

from pathlib import Path
from uuid import uuid4
from threading import RLock
from typing import Literal

import requests

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException
)

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from pydantic import BaseModel, Field

from backend.rag_engine import RAGEngine


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DOCUMENT_DIR = BASE_DIR / "documents"
FRONTEND_DIR = BASE_DIR / "frontend"
REPORT_DIR = BASE_DIR / "reports"
CORPUS_DIR = BASE_DIR / "corpus"

DOCUMENT_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)
CORPUS_DIR.mkdir(exist_ok=True)

MAX_FILE_SIZE = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".docx"
}

BENCHMARK_PATH = REPORT_DIR / "retrieval_benchmark.json"

COMPARISON_PATH = REPORT_DIR / "chunking_comparison.json"


# ==========================================
# APPLICATION INITIALIZATION
# ==========================================

app = FastAPI(
    title="DocuMind AI V2",
    description=(
        "AI Document Intelligence System with "
        "Comparative Chunking and RAG Evaluation"
    ),
    version="2.0.0"
)

engine = RAGEngine(strategy="fixed")

workspace_lock = RLock()


# ==========================================
# REQUEST MODELS
# ==========================================

class QuestionRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000
    )


class StrategyRequest(BaseModel):

    strategy: Literal["fixed", "recursive"]

    reset_workspace: bool = False


# ==========================================
# REPORT UTILITIES
# ==========================================

def read_report(path):

    if not path.is_file():

        raise HTTPException(
            status_code=404,
            detail="Evaluation report is not available yet."
        )

    try:

        with path.open(
            "r",
            encoding="utf-8-sig"
        ) as report_file:

            return json.load(report_file)

    except (OSError, json.JSONDecodeError):

        raise HTTPException(
            status_code=500,
            detail="Evaluation report could not be read."
        )


# ==========================================
# SYSTEM HEALTH
# ==========================================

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
            for model in response.json().get(
                "models", []
            )
        ]

        ready = (
            engine.model_name in models
            and any(
                name.split(":")[0]
                == engine.embedding_model.split(":")[0]
                for name in models
            )
        )

        return {
            "status": "online",
            "version": "2.0.0",
            "ollama": "connected",
            "models_ready": ready,
            "models": models,
            "strategy": engine.strategy,
            "benchmark_available": BENCHMARK_PATH.is_file()
        }

    except requests.RequestException:

        return {
            "status": "online",
            "version": "2.0.0",
            "ollama": "disconnected",
            "models_ready": False,
            "strategy": engine.strategy,
            "benchmark_available": BENCHMARK_PATH.is_file()
        }


# ==========================================
# CHUNKING STRATEGIES
# ==========================================

@app.get("/api/strategies")
def get_strategies():

    with workspace_lock:

        return {
            "current_strategy": engine.strategy,

            "current_configuration":
                engine.get_chunking_config(),

            "available_strategies": [

                {
                    "id": "fixed",
                    "name": "Fixed Sliding Window",
                    "chunk_size": 180,
                    "overlap": 40,
                    "unit": "words",
                    "description": (
                        "Splits document text into "
                        "fixed-size overlapping word windows."
                    )
                },

                {
                    "id": "recursive",
                    "name": "Recursive Character Chunking",
                    "chunk_size": 1100,
                    "overlap": 240,
                    "unit": "characters",
                    "description": (
                        "Prioritizes paragraph, sentence "
                        "and other text boundaries."
                    )
                }

            ]
        }


# ==========================================
# CHANGE ACTIVE STRATEGY
# ==========================================

@app.post("/api/strategy")
def change_strategy(data: StrategyRequest):

    with workspace_lock:

        if data.strategy == engine.strategy:

            return {
                "message": "Strategy is already active.",
                "strategy": engine.strategy,
                "configuration":
                    engine.get_chunking_config(),
                "workspace_reset": False
            }

        has_documents = (
            engine.get_stats()["chunks"] > 0
        )

        if has_documents and not data.reset_workspace:

            raise HTTPException(
                status_code=409,
                detail=(
                    "Changing strategy requires clearing "
                    "the current workspace. "
                    "Please confirm the reset."
                )
            )

        if has_documents:

            engine.reset()

        engine.set_strategy(data.strategy)

        return {
            "message": "Chunking strategy updated.",
            "strategy": engine.strategy,
            "configuration":
                engine.get_chunking_config(),
            "workspace_reset": has_documents
        }


# ==========================================
# DOCUMENT UPLOAD
# ==========================================

@app.post("/api/upload")
def upload_document(
    file: UploadFile = File(...)
):

    filename = Path(
        file.filename or ""
    ).name

    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:

        raise HTTPException(
            status_code=400,
            detail="Unsupported file format."
        )

    content = file.file.read(
        MAX_FILE_SIZE + 1
    )

    if not content:

        raise HTTPException(
            status_code=400,
            detail="The uploaded document is empty."
        )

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

        with workspace_lock:

            total_chunks = engine.add_document(
                file_path
            )

            stats = engine.get_stats()

            return {
                "message": (
                    "Document processed successfully."
                ),
                "filename": filename,
                "chunks": total_chunks,
                "strategy": engine.strategy,
                "indexed_pages": stats.get(
                    "indexed_pages", 0
                ),
                "statistics": stats
            }

    except requests.RequestException:

        raise HTTPException(
            status_code=503,
            detail=(
                "Embedding model unavailable. "
                "Check Ollama and nomic-embed-text."
            )
        )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:

        raise HTTPException(
            status_code=400,
            detail=(
                "Document processing failed. "
                "Check that the document is readable."
            )
        )

    finally:

        shutil.rmtree(
            upload_folder,
            ignore_errors=True
        )


# ==========================================
# AI QUESTION ANSWERING
# ==========================================

@app.post("/api/ask")
def ask_question(data: QuestionRequest):

    question = data.question.strip()

    if not question:

        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    with workspace_lock:

        if engine.get_stats()["chunks"] == 0:

            raise HTTPException(
                status_code=400,
                detail="Upload a document first."
            )

        try:

            result = engine.answer_question(
                question
            )

            result["strategy"] = engine.strategy

            return result

        except requests.RequestException:

            raise HTTPException(
                status_code=503,
                detail=(
                    "Local AI unavailable. "
                    "Make sure Ollama is running."
                )
            )


# ==========================================
# WORKSPACE STATISTICS
# ==========================================

@app.get("/api/stats")
def statistics():

    with workspace_lock:

        stats = engine.get_stats()

        stats["version"] = "2.0.0"

        stats["benchmark_available"] = (
            BENCHMARK_PATH.is_file()
        )

        stats["comparison_available"] = (
            COMPARISON_PATH.is_file()
        )

        return stats


# ==========================================
# RESET WORKSPACE
# ==========================================

@app.post("/api/reset")
def reset_documents():

    with workspace_lock:

        engine.reset()

        return {
            "message": "Document session cleared.",
            "strategy": engine.strategy,
            "statistics": engine.get_stats()
        }


# ==========================================
# STRUCTURAL CHUNKING COMPARISON
# ==========================================

@app.get("/api/evaluation/comparison")
def chunking_comparison():

    return read_report(COMPARISON_PATH)


# ==========================================
# COMPLETE BENCHMARK RESULTS
# ==========================================

@app.get("/api/evaluation/benchmark")
def benchmark_results():

    return read_report(BENCHMARK_PATH)


# ==========================================
# EVALUATION SUMMARY
# ==========================================

@app.get("/api/evaluation/summary")
def evaluation_summary():

    if not BENCHMARK_PATH.is_file():

        return {
            "available": False,
            "status": "pending",
            "winner": None,
            "strategies": [],
            "message": (
                "Run the retrieval benchmark "
                "to generate evaluation results."
            )
        }

    report = read_report(BENCHMARK_PATH)

    strategies = []

    for item in report.get("strategies", []):

        strategies.append({
            "strategy": item.get("strategy"),
            "configuration": item.get("configuration"),
            "metrics": item.get("metrics", {}),
            "indexing_seconds":
                item.get("indexing_seconds"),
            "system_stats":
                item.get("system_stats", {})
        })

    return {
        "available": True,
        "status": "completed",
        "project": report.get("project"),
        "generated_at": report.get("generated_at"),
        "top_k": report.get("top_k"),
        "retrieval_threshold":
            report.get("retrieval_threshold"),
        "winner": report.get("winner"),
        "strategies": strategies
    }


# ==========================================
# WINNING STRATEGY RECOMMENDATION
# ==========================================

@app.get("/api/evaluation/recommendation")
def recommended_strategy():

    if not BENCHMARK_PATH.is_file():

        return {
            "available": False,
            "recommended_strategy": None,
            "message": "Benchmark results are pending."
        }

    report = read_report(BENCHMARK_PATH)

    winner = report.get("winner") or {}

    strategy = winner.get("strategy")

    if strategy not in {"fixed", "recursive"}:

        return {
            "available": True,
            "recommended_strategy": None,
            "winner": winner,
            "message": (
                "No unique winning strategy was identified."
            )
        }

    return {
        "available": True,
        "recommended_strategy": strategy,
        "winner": winner,
        "message": (
            "Recommendation is based on the measured "
            "retrieval F1 of the tested configurations."
        )
    }


# ==========================================
# CORPUS INFORMATION
# ==========================================

@app.get("/api/corpus")
def corpus_information():

    import fitz

    files = []

    total_pages = 0
    readable_pages = 0

    for path in sorted(
        CORPUS_DIR.glob("*.pdf")
    ):

        try:

            with fitz.open(path) as document:

                page_count = len(document)

                readable_count = sum(
                    1
                    for page in document
                    if len(
                        page.get_text().split()
                    ) >= 30
                )

            total_pages += page_count

            readable_pages += readable_count

            files.append({
                "filename": path.name,
                "pages": page_count,
                "readable_pages": readable_count,
                "size_bytes": path.stat().st_size
            })

        except Exception:

            files.append({
                "filename": path.name,
                "status": "unreadable"
            })

    return {
        "documents": files,
        "total_documents": len(files),
        "total_pages": total_pages,
        "readable_pages": readable_pages,
        "minimum_required_pages": 50,
        "requirement_met": readable_pages >= 50
    }


# ==========================================
# REPORT DOWNLOADS
# ==========================================

@app.get("/api/evaluation/download/{report_format}")
def download_report(
    report_format: Literal["json", "csv"]
):

    path = REPORT_DIR / (
        f"retrieval_benchmark.{report_format}"
    )

    if not path.is_file():

        raise HTTPException(
            status_code=404,
            detail="Evaluation report is not available."
        )

    media_type = (
        "application/json"
        if report_format == "json"
        else "text/csv"
    )

    return FileResponse(
        path=str(path),
        media_type=media_type,
        filename=path.name
    )


# ==========================================
# FRONTEND STATIC FILES
# KEEP THIS SECTION AT THE END
# ==========================================

app.mount(
    "/",
    StaticFiles(
        directory=str(FRONTEND_DIR),
        html=True
    ),
    name="frontend"
)
