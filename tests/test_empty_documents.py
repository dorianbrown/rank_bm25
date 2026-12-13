import numpy as np
import pytest

from rank_bm25 import BM25L, BM25Okapi, BM25Plus


@pytest.mark.parametrize("model", [BM25Okapi, BM25L, BM25Plus])
def test_empty_document_with_full_length_normalization(model):
    documents = ["", "quartz", "feldspar"]
    index = model([text.split() for text in documents], b=1.0)
    query = ["quartz"]

    with np.errstate(invalid="raise", divide="raise"):
        scores = index.get_scores(query)
        batch = index.get_batch_scores(query, [2, 0, 1, 0])
        assert index.get_top_n(query, documents, n=1) == ["quartz"]

    assert np.isfinite(scores).all()
    # An empty document gets the same baseline as any other non-match.
    assert scores[0] == scores[2] < scores[1]
    np.testing.assert_allclose(batch, scores[[2, 0, 1, 0]])
