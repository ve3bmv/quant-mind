"""The OpenAI embedding client must pair each vector with its own input."""

import unittest
from types import SimpleNamespace
from unittest import mock

from quantmind.library._internal import index_embeddings
from quantmind.library._internal.index_embeddings import (
    _OpenAIEmbeddingProvider,
)


class _Client:
    def __init__(self, indexes: list[int]) -> None:
        self.indexes = indexes
        self.closed = 0
        self.embeddings = SimpleNamespace(create=self._create)

    async def _create(self, **kwargs):
        return SimpleNamespace(
            data=[
                SimpleNamespace(index=index, embedding=[float(index + 1), 1.0])
                for index in self.indexes
            ]
        )

    async def close(self) -> None:
        self.closed += 1


class OpenAIEmbeddingProviderTests(unittest.IsolatedAsyncioTestCase):
    async def _embed(self, indexes: list[int], texts: list[str]):
        client = _Client(indexes)
        with mock.patch.object(index_embeddings, "AsyncOpenAI", lambda: client):
            provider = _OpenAIEmbeddingProvider()
            try:
                return await provider.embed(
                    texts, model="fake", dimensions=None
                )
            finally:
                await provider.close()

    async def test_vectors_are_returned_in_input_order(self):
        self.assertEqual(
            await self._embed([2, 0, 1], ["a", "b", "c"]),
            [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]],
        )

    async def test_duplicate_missing_or_out_of_range_indexes_are_refused(self):
        for indexes in (
            [0, 0],
            [1, 1],
            [0, 2],
            [1, 2],
            [0],
            [0, 1, 2],
            [-1, 0],
        ):
            with self.subTest(indexes=indexes):
                with self.assertRaisesRegex(ValueError, "response indexes"):
                    await self._embed(indexes, ["a", "b"])


if __name__ == "__main__":
    unittest.main()
