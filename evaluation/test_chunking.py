
import unittest

from backend.chunking import (
    fixed_size_chunking,
    recursive_chunking,
    create_strategy_chunks
)


class ChunkingTests(unittest.TestCase):

    def setUp(self):

        self.text = (
            "Artificial intelligence supports intelligent systems. "
            "Machine learning identifies patterns in data. "
            "Risk management supports responsible AI development.\n\n"
        ) * 100


    def test_fixed_chunk_size(self):

        chunks = fixed_size_chunking(self.text)

        self.assertGreater(len(chunks), 1)

        for chunk in chunks:

            self.assertLessEqual(
                len(chunk.split()),
                180
            )


    def test_fixed_overlap(self):

        chunks = fixed_size_chunking(self.text)

        for first, second in zip(
            chunks,
            chunks[1:]
        ):

            self.assertEqual(
                first.split()[-40:],
                second.split()[:40]
            )


    def test_recursive_chunk_size(self):

        chunks = recursive_chunking(self.text)

        self.assertGreater(len(chunks), 1)

        for chunk in chunks:

            self.assertLessEqual(
                len(chunk),
                1100
            )


    def test_empty_document(self):

        self.assertEqual(
            fixed_size_chunking(""),
            []
        )

        self.assertEqual(
            recursive_chunking(""),
            []
        )


    def test_invalid_configuration(self):

        with self.assertRaises(ValueError):

            fixed_size_chunking(
                self.text,
                chunk_size=100,
                overlap=100
            )


    def test_source_metadata(self):

        pages = [

            {
                "source": "test.pdf",
                "page": 5,
                "text": self.text
            }

        ]

        for strategy in ("fixed", "recursive"):

            chunks = create_strategy_chunks(
                pages,
                strategy=strategy
            )

            self.assertGreater(len(chunks), 0)

            for chunk in chunks:

                self.assertEqual(
                    chunk["source"],
                    "test.pdf"
                )

                self.assertEqual(
                    chunk["page"],
                    5
                )

                self.assertEqual(
                    chunk["strategy"],
                    strategy
                )


    def test_unique_chunk_ids(self):

        pages = [

            {
                "source": "test.pdf",
                "page": 1,
                "text": self.text
            },

            {
                "source": "test.pdf",
                "page": 2,
                "text": self.text
            }

        ]

        for strategy in ("fixed", "recursive"):

            chunks = create_strategy_chunks(
                pages,
                strategy=strategy
            )

            ids = [
                chunk["chunk_id"]
                for chunk in chunks
            ]

            self.assertEqual(
                len(ids),
                len(set(ids))
            )


    def test_invalid_strategy(self):

        pages = [

            {
                "source": "test.pdf",
                "page": 1,
                "text": self.text
            }

        ]

        with self.assertRaises(ValueError):

            create_strategy_chunks(
                pages,
                strategy="invalid"
            )


if __name__ == "__main__":

    unittest.main(verbosity=2)
