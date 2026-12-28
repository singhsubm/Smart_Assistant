import unittest

from document_pipeline import TextChunk, chunk_pages, rank_chunks, tokenize


class DocumentPipelineTests(unittest.TestCase):
    def test_tokenize_normalizes_case_and_punctuation(self):
        self.assertEqual(
            tokenize("Agent-Task, AGENT! v2"),
            ["agent", "task", "agent", "v2"],
        )

    def test_chunking_preserves_page_provenance_and_overlap(self):
        pages = [(1, "one two three four five six seven eight nine ten")]
        chunks = chunk_pages(pages, max_words=4, overlap_words=1)
        self.assertEqual([chunk.page_number for chunk in chunks], [1, 1, 1])
        self.assertEqual(chunks[0].text, "one two three four")
        self.assertEqual(chunks[1].text, "four five six seven")
        self.assertEqual(chunks[1].start_word, 3)

    def test_empty_pages_are_skipped(self):
        self.assertEqual(chunk_pages([(1, "  "), (2, "useful evidence")]), [
            TextChunk("p2-w0-2", 2, "useful evidence", 0, 2)
        ])

    def test_chunk_parameters_are_validated(self):
        with self.assertRaises(ValueError):
            chunk_pages([(1, "hello")], max_words=0)
        with self.assertRaises(ValueError):
            chunk_pages([(1, "hello")], max_words=2, overlap_words=2)

    def test_ranker_returns_relevant_passage_first(self):
        chunks = [
            TextChunk(
                "p1", 1,
                "The benchmark uses hidden tests to measure model correctness.",
                0, 9,
            ),
            TextChunk(
                "p2", 2,
                "A cooking recipe lists flour, water, and salt.",
                0, 8,
            ),
        ]
        ranked = rank_chunks("How do hidden tests measure correctness?", chunks)
        self.assertEqual(ranked[0][0].chunk_id, "p1")
        self.assertGreater(ranked[0][1], 0)

    def test_ranker_handles_empty_query_and_invalid_top_k(self):
        chunks = [TextChunk("p1", 1, "model evaluation", 0, 2)]
        self.assertEqual(rank_chunks("!!!", chunks), [])
        with self.assertRaises(ValueError):
            rank_chunks("model", chunks, top_k=0)


if __name__ == "__main__":
    unittest.main()
