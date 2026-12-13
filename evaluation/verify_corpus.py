
from pathlib import Path
import fitz

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = BASE_DIR / "corpus"

total_pages = 0
total_words = 0
readable_pages = 0

files = sorted(CORPUS_DIR.glob("*.pdf"))

print("=" * 60)
print("DOCUMIND AI V2 - CORPUS VERIFICATION")
print("=" * 60)

for path in files:

    with fitz.open(path) as document:

        pages = len(document)
        words = 0
        readable = 0

        for page in document:

            text = page.get_text().strip()

            count = len(text.split())

            words += count

            if count >= 30:

                readable += 1

        total_pages += pages
        total_words += words
        readable_pages += readable

        print(f"\nDocument: {path.name}")
        print(f"Pages: {pages}")
        print(f"Readable pages: {readable}")
        print(f"Words: {words:,}")

print("\n" + "=" * 60)

print(f"Total Documents: {len(files)}")
print(f"Total Pages: {total_pages}")
print(f"Readable Pages: {readable_pages}")
print(f"Total Words: {total_words:,}")

if readable_pages >= 50:

    print("\nSTATUS: CORPUS REQUIREMENT PASSED")

else:

    print("\nSTATUS: CORPUS REQUIREMENT FAILED")

    raise SystemExit(1)

print("=" * 60)