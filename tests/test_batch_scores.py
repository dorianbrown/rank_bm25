import pytest

from rank_bm25 import BM25L, BM25Okapi, BM25Plus


@pytest.mark.parametrize("scorer", [BM25Okapi, BM25L, BM25Plus])
@pytest.mark.parametrize("ids", [(), (1,), (2, 0), (0, 2, 0)])
def test_tuple_ids_match_list_ids(scorer, ids):
    model = scorer([["tea"], ["cup"], ["milk"]])
    expected = model.get_scores(["tea"])[list(ids)].tolist()
    assert model.get_batch_scores(["tea"], list(ids)) == expected
    assert model.get_batch_scores(["tea"], ids) == expected
