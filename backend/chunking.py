
"""
DocuMind AI V2
Document Chunking Strategies
"""

import re


# STRATEGY A
# FIXED SLIDING WINDOW

def fixed_size_chunking(
    text,
    chunk_size=180,
    overlap=40
):

    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk configuration")

    words = text.split()

    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):

        end = start + chunk_size

        chunk = " ".join(words[start:end])

        if chunk.strip():

            chunks.append(chunk)

        if end >= len(words):

            break

    return chunks


# STRATEGY B
# RECURSIVE CHARACTER CHUNKING

def recursive_chunking(
    text,
    chunk_size=1100,
    overlap=240
):

    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk configuration")

    separators = [
        "\n\n",
        "\n",
        ". ",
        "; ",
        ", ",
        " ",
        ""
    ]

    def split_recursive(value, level=0):

        if len(value) <= chunk_size:

            return [value]

        separator = separators[level]

        if not separator:

            return [
                value[i:i + chunk_size]
                for i in range(
                    0,
                    len(value),
                    chunk_size
                )
            ]

        parts = value.split(separator)

        pieces = []

        for index, part in enumerate(parts):

            if index < len(parts) - 1:

                part += separator

            if len(part) > chunk_size:

                pieces.extend(
                    split_recursive(part, level + 1)
                )

            elif part:

                pieces.append(part)

        return pieces

    pieces = split_recursive(text)

    chunks = []

    current = ""

    for piece in pieces:

        if len(current) + len(piece) <= chunk_size:

            current += piece

        else:

            if current.strip():

                chunks.append(current.strip())

            carry = current[-overlap:] if overlap else ""

            available = chunk_size - len(piece)

            carry = carry[-available:] if available > 0 else ""

            current = carry + piece

    if current.strip():

        chunks.append(current.strip())

    return chunks


# UNIFIED CHUNKING INTERFACE

def create_strategy_chunks(
    pages,
    strategy="fixed"
):

    chunks = []

    for page in pages:

        text = page.get("text", "").strip()

        if not text:

            continue

        if strategy == "fixed":

            passages = fixed_size_chunking(text)

        elif strategy == "recursive":

            passages = recursive_chunking(text)

        else:

            raise ValueError(
                f"Unknown chunking strategy: {strategy}"
            )

        for passage in passages:

            chunks.append({

                "chunk_id": len(chunks),

                "source": page["source"],

                "page": page.get("page"),

                "text": passage,

                "strategy": strategy

            })

    return chunks
