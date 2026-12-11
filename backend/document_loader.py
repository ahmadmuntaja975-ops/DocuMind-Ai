
from pathlib import Path
import fitz
from docx import Document


def extract_document(file_path):

    path = Path(file_path)
    extension = path.suffix.lower()
    pages = []

    if extension == ".pdf":

        with fitz.open(str(path)) as document:

            for number, page in enumerate(document, start=1):

                pages.append({
                    "source": path.name,
                    "page": number,
                    "text": page.get_text().strip()
                })

    elif extension == ".txt":

        pages.append({
            "source": path.name,
            "page": None,
            "text": path.read_text(
                encoding="utf-8",
                errors="replace"
            )
        })

    elif extension == ".docx":

        document = Document(str(path))

        text = "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
        )

        pages.append({
            "source": path.name,
            "page": None,
            "text": text
        })

    else:

        raise ValueError("Unsupported file format.")

    return pages


def create_chunks(pages, chunk_size=180, overlap=40):

    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk settings.")

    chunks = []

    for page in pages:

        words = page["text"].split()
        start = 0

        while start < len(words):

            end = min(start + chunk_size, len(words))

            text = " ".join(words[start:end])

            if text.strip():

                chunks.append({
                    "source": page["source"],
                    "page": page["page"],
                    "text": text,
                    "chunk_id": len(chunks) + 1
                })

            if end == len(words):
                break

            start = end - overlap

    return chunks
