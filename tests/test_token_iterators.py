import numpy as np
import pytest

from rank_bm25 import BM25L, BM25Okapi, BM25Plus


@pytest.mark.parametrize("algorithm", [BM25Okapi, BM25L, BM25Plus])
def test_documents_can_be_one_shot_token_iterators(algorithm):
    documents = [["blue", "blue", "sky"], [], ["green", "field"], ["rain"]]
    expected = algorithm(documents)
    actual = algorithm(iter(doc) for doc in documents)

    assert actual.doc_len == [3, 0, 2, 1]
    assert actual.avgdl == expected.avgdl
    assert actual.doc_freqs == expected.doc_freqs
    assert actual.idf == expected.idf
    query = ["blue", "rain"]
    np.testing.assert_allclose(actual.get_scores(query), expected.get_scores(query))
    ids = [3, 1, 0]
    np.testing.assert_allclose(
        actual.get_batch_scores(query, ids), expected.get_batch_scores(query, ids)
    )
