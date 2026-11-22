"""Ranking must match the index-rebuilding LlamaIndex path exactly."""

import random
import sqlite3
import struct
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from llama_index.core import VectorStoreIndex
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.schema import QueryBundle, TextNode

from quantmind.library import LocalKnowledgeLibrary, SemanticQuery
from quantmind.library._internal.llamaindex_retriever import (
    _decode_stored_vector,
    _IndexRecord,
    _LlamaIndexRetriever,
)
from tests.library.test_local import _FakeEmbeddingProvider, _news


def _record(
    target_id: str, vector: list[float], *, item_type: str = "news"
) -> _IndexRecord:
    return _IndexRecord(
        target_id=target_id,
        owner_kind="knowledge",
        item_id=uuid4(),
        node_id=None,
        item_type=item_type,
        source_revision_id=None,
        artifact_kind="knowledge",
        projection_kind="flat",
        projection_version="1",
        embedding_model="fake",
        projection_hash="hash",
        matched_text=f"text {target_id}",
        as_of=0.0,
        available_at=None,
        source_kind="rss",
        confidence="medium",
        tags=frozenset(),
        tree_id=None,
        dimension=len(vector),
        embedding=struct.pack(f"<{len(vector)}f", *vector),
    )


def _reference_rank(
    records: tuple[_IndexRecord, ...],
    query_vector: list[float],
    *,
    top_k: int,
) -> list[tuple[str, float]]:
    """The previous implementation: rebuild a VectorStoreIndex per search."""
    if not records:
        return []
    dimension = records[0].dimension
    nodes = [
        TextNode(
            id_=record.target_id,
            text=record.matched_text,
            embedding=_decode_stored_vector(
                record.embedding, record.dimension, record.target_id
            ),
        )
        for record in records
    ]
    index = VectorStoreIndex(
        nodes=nodes, embed_model=MockEmbedding(embed_dim=dimension)
    )
    retriever = index.as_retriever(similarity_top_k=min(top_k, len(records)))
    ranked = [
        (result.node_id, float(result.score or 0.0))
        for result in retriever.retrieve(
            QueryBundle(query_str="", embedding=list(query_vector))
        )
    ]
    return sorted(ranked, key=lambda pair: (-pair[1], pair[0]))


def _ranked(
    records: tuple[_IndexRecord, ...],
    query_vector: list[float],
    *,
    top_k: int,
) -> list[tuple[str, float]]:
    retriever = _LlamaIndexRetriever(records)
    return [
        (result.record.target_id, result.score)
        for result in retriever.rank(records, query_vector, top_k=top_k)
    ]


class RetrieverRankTests(unittest.TestCase):
    def test_random_vectors_match_reference_ids_and_scores_exactly(self):
        rng = random.Random(20261122)
        for count, dimension in ((1, 3), (7, 4), (60, 16), (200, 8)):
            records = tuple(
                _record(
                    f"t{index:04d}",
                    [rng.uniform(-1, 1) for _ in range(dimension)],
                )
                for index in rng.sample(range(count * 3), count)
            )
            query = [rng.uniform(-1, 1) for _ in range(dimension)]
            for top_k in (1, 2, count - 1, count, count + 5):
                if top_k < 1:
                    continue
                with self.subTest(count=count, top_k=top_k):
                    self.assertEqual(
                        _ranked(records, query, top_k=top_k),
                        _reference_rank(records, query, top_k=top_k),
                    )

    def test_ties_across_the_top_k_boundary_pick_the_same_ids(self):
        tied = [0.5, 0.25, -0.75]
        records = tuple(
            _record(target_id, vector)
            for target_id, vector in (
                ("m", tied),
                ("b", tied),
                ("z", tied),
                ("a", tied),
                ("q", [1.0, 0.0, 0.0]),
                ("c", tied),
            )
        )
        query = [0.5, 0.25, -0.75]
        for top_k in (1, 2, 3, 4, 5, 6):
            with self.subTest(top_k=top_k):
                actual = _ranked(records, query, top_k=top_k)
                self.assertEqual(
                    actual, _reference_rank(records, query, top_k=top_k)
                )
                self.assertEqual(len(actual), top_k)

    def test_same_vector_under_different_ids_stays_separate(self):
        records = (
            _record("x", [1.0, 2.0]),
            _record("y", [1.0, 2.0]),
            _record("w", [2.0, 1.0]),
        )
        actual = _ranked(records, [1.0, 2.0], top_k=3)
        self.assertEqual(actual, _reference_rank(records, [1.0, 2.0], top_k=3))
        self.assertEqual({target for target, _ in actual}, {"x", "y", "w"})

    def test_filtered_subset_matches_reference(self):
        rng = random.Random(7)
        records = tuple(
            _record(
                f"t{index}",
                [rng.uniform(-1, 1) for _ in range(5)],
                item_type="thesis" if index % 3 else "news",
            )
            for index in range(40)
        )
        retriever = _LlamaIndexRetriever(records)
        subset = retriever.filter(
            SemanticQuery(text="q", item_types=["thesis"], top_k=10)
        )
        query = [rng.uniform(-1, 1) for _ in range(5)]
        self.assertEqual(
            [
                (result.record.target_id, result.score)
                for result in retriever.rank(subset, query, top_k=10)
            ],
            _reference_rank(subset, query, top_k=10),
        )

    def test_empty_text_records_are_left_out_like_the_reference(self):
        blank = _record("blank", [1.0, 2.0, 3.0])
        blank = blank.__class__(**{**blank.__dict__, "matched_text": ""})
        spaces = _record("spaces", [1.0, 2.0, 2.9])
        spaces = spaces.__class__(**{**spaces.__dict__, "matched_text": " "})
        other = _record("other", [3.0, 2.0, 1.0])
        query = [1.0, 2.0, 3.0]
        for records in ((blank, other), (other, blank, spaces), (blank,)):
            for top_k in (1, 2, 5):
                with self.subTest(count=len(records), top_k=top_k):
                    actual = _ranked(records, query, top_k=top_k)
                    self.assertEqual(
                        actual, _reference_rank(records, query, top_k=top_k)
                    )
                    self.assertNotIn("blank", [t for t, _ in actual])
        corrupt = blank.__class__(**{**blank.__dict__, "embedding": b"bad"})
        with self.assertRaisesRegex(RuntimeError, "byte length"):
            _LlamaIndexRetriever((other, corrupt))

    def test_empty_candidates_and_dimension_mismatch(self):
        retriever = _LlamaIndexRetriever((_record("a", [1.0, 2.0]),))
        self.assertEqual(retriever.rank((), [1.0, 2.0], top_k=3), [])
        with self.assertRaisesRegex(ValueError, "dimension mismatch"):
            retriever.rank(
                (_record("a", [1.0, 2.0]),), [1.0, 2.0, 3.0], top_k=1
            )

    def test_corrupt_record_fails_at_construction_even_if_filtered_out(self):
        good = _record("good", [1.0, 2.0], item_type="thesis")
        for blob, message in (
            (b"bad", "byte length"),
            (struct.pack("<2f", float("nan"), 1.0), "non-finite"),
            (struct.pack("<2f", 0.0, 0.0), "zero vector"),
        ):
            bad = _record("bad", [1.0, 2.0], item_type="news")
            bad = bad.__class__(**{**bad.__dict__, "embedding": blob})
            with self.subTest(message=message):
                with self.assertRaisesRegex(RuntimeError, message):
                    _LlamaIndexRetriever((good, bad))

    def test_duplicate_targets_in_one_ranking_are_rejected(self):
        first = _record("same", [1.0, 2.0])
        second = _record("same", [2.0, 1.0])
        retriever = _LlamaIndexRetriever((first, second))
        with self.assertRaisesRegex(RuntimeError, "duplicate search targets"):
            retriever.rank((first, second), [1.0, 2.0], top_k=2)


class LibraryFreshnessTests(unittest.IsolatedAsyncioTestCase):
    async def test_search_sees_put_update_and_delete_after_a_search(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "library.db"
            library = await LocalKnowledgeLibrary.open(
                path,
                embedding_model="fake-2d",
                embedding_dimensions=2,
                _embedding_provider=_FakeEmbeddingProvider(),
            )
            try:
                first = _news("First headline")
                await library.put(first)
                query = SemanticQuery(text="query", top_k=10)
                hits = await library.search(query)
                self.assertEqual([hit.item_id for hit in hits], [first.id])

                second = _news("Second headline")
                await library.put(second)
                hits = await library.search(query)
                self.assertEqual(
                    {hit.item_id for hit in hits}, {first.id, second.id}
                )

                updated = _news("First headline rewritten", item_id=first.id)
                await library.put(updated)
                hits = await library.search(query)
                texts = {hit.item_id: hit.matched_text for hit in hits}
                self.assertIn("First headline rewritten", texts[first.id])
                self.assertEqual(len(hits), 2)

                await library.delete(second.id)
                hits = await library.search(query)
                self.assertEqual([hit.item_id for hit in hits], [first.id])
            finally:
                await library.close()
            with sqlite3.connect(path) as db:
                columns = db.execute(
                    "SELECT name FROM pragma_table_info('semantic_records') "
                    "WHERE pk = 1"
                ).fetchall()
            self.assertEqual(columns, [("target_id",)])


if __name__ == "__main__":
    unittest.main()
