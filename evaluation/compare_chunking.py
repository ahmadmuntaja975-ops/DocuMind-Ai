
import json
import time
import statistics

from pathlib import Path
from datetime import datetime, timezone

from backend.document_loader import extract_document
from backend.chunking import create_strategy_chunks


BASE_DIR = Path(__file__).resolve().parent.parent

CORPUS_DIR = BASE_DIR / "corpus"

REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def load_corpus():

    pages = []

    files = sorted(CORPUS_DIR.glob("*.pdf"))

    if not files:

        raise FileNotFoundError(
            "No PDF files found in corpus directory."
        )

    for file in files:

        print(f"Loading: {file.name}")

        extracted = extract_document(str(file))

        pages.extend(extracted)

    return pages


def compare_strategy(pages, strategy):

    print(f"\nTesting strategy: {strategy}")

    start = time.perf_counter()

    chunks = create_strategy_chunks(
        pages,
        strategy=strategy
    )

    elapsed = time.perf_counter() - start

    word_counts = [

        len(chunk["text"].split())

        for chunk in chunks

    ]

    character_counts = [

        len(chunk["text"])

        for chunk in chunks

    ]

    if not chunks:

        raise ValueError("No chunks generated.")

    result = {

        "strategy": strategy,

        "total_chunks": len(chunks),

        "average_words": round(
            statistics.mean(word_counts),
            2
        ),

        "minimum_words": min(word_counts),

        "maximum_words": max(word_counts),

        "average_characters": round(
            statistics.mean(character_counts),
            2
        ),

        "minimum_characters": min(
            character_counts
        ),

        "maximum_characters": max(
            character_counts
        ),

        "chunking_time_seconds": round(
            elapsed,
            6
        ),

        "source_pages_covered": len({

            (
                chunk["source"],
                chunk["page"]
            )

            for chunk in chunks

        })

    }

    for key, value in result.items():

        print(f"{key}: {value}")

    return result, chunks


def main():

    print("=" * 65)

    print("DOCUMIND AI V2")

    print("CHUNKING STRATEGY COMPARISON")

    print("=" * 65)

    pages = load_corpus()

    readable_pages = [

        page for page in pages

        if len(
            page.get("text", "").split()
        ) >= 30

    ]

    if len(readable_pages) < 50:

        raise ValueError(
            "Corpus must contain at least 50 readable pages."
        )

    print(f"\nExtracted pages: {len(pages)}")

    print(f"Readable pages: {len(readable_pages)}")

    results = []

    for strategy in ("fixed", "recursive"):

        result, chunks = compare_strategy(
            pages,
            strategy
        )

        results.append(result)

        output_path = (
            REPORT_DIR / f"{strategy}_chunks.json"
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                chunks,
                file,
                indent=2,
                ensure_ascii=False
            )

    report = {

        "project": "DocuMind AI V2",

        "evaluation_type":
            "Structural chunking comparison",

        "generated_at":
            datetime.now(timezone.utc).isoformat(),

        "corpus_files": [

            file.name

            for file in sorted(
                CORPUS_DIR.glob("*.pdf")
            )

        ],

        "extracted_pages": len(pages),

        "readable_pages": len(readable_pages),

        "configuration": {

            "fixed": {

                "chunk_size_words": 180,

                "overlap_words": 40

            },

            "recursive": {

                "chunk_size_characters": 1100,

                "maximum_overlap_characters": 240

            }

        },

        "results": results,

        "conclusion":
            "Retrieval benchmark required before selecting a winning strategy."

    }

    report_path = (
        REPORT_DIR / "chunking_comparison.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 65)

    print("STRUCTURAL COMPARISON COMPLETED")

    print(f"Report saved: {report_path}")

    print("=" * 65)


if __name__ == "__main__":

    main()
