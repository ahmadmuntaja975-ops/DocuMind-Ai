
import json

from pathlib import Path

from backend.document_loader import extract_document


BASE_DIR = Path(__file__).resolve().parent.parent

CORPUS_DIR = BASE_DIR / "corpus"

DATASET_DIR = BASE_DIR / "datasets"

DATASET_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def main():

    pages = []

    for path in sorted(CORPUS_DIR.glob("*.pdf")):

        print(f"Extracting: {path.name}")

        for page in extract_document(str(path)):

            text = page.get("text", "").strip()

            if len(text.split()) < 30:

                continue

            pages.append({

                "source": page["source"],

                "page": page["page"],

                "text": text

            })

    if len(pages) < 50:

        raise ValueError(
            "At least 50 readable pages required."
        )

    output = DATASET_DIR / "corpus_pages.json"

    with output.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            pages,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("=" * 60)

    print(f"Readable pages: {len(pages)}")

    print(f"Saved: {output}")

    print("=" * 60)


if __name__ == "__main__":

    main()
