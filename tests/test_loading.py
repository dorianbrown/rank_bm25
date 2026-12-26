import sys
import os
import pytest
myPath = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, myPath + '/../')

from rank_bm25 import BM25Okapi, BM25L, BM25Plus
import re


corpus = [
    "Hello there good man!",
    "It is quite windy in London",
    "How is the weather today?"
]
tokenized_corpus = [doc.split(" ") for doc in corpus]

algs = [
    BM25Okapi(tokenized_corpus),
    BM25L(tokenized_corpus),
    BM25Plus(tokenized_corpus)
]


def test_corpus_loading():
    for alg in algs:
        assert alg.corpus_size == 3
        assert alg.avgdl == 5
        assert alg.doc_len == [4, 6, 5]


@pytest.mark.parametrize("documents", [corpus[:-1], ["extra"] + corpus])
def test_get_top_n_rejects_mismatched_document_count(documents):
    for alg in algs:
        with pytest.raises(ValueError, match="index corpus"):
            alg.get_top_n(["London"], documents, n=1)


def test_get_top_n_returns_matching_document():
    for alg in algs:
        assert alg.get_top_n(["London"], corpus, n=1) == [corpus[1]]


def tokenizer(doc):
    return doc.split(" ")


def test_tokenizer():
    bm25 = BM25Okapi(corpus, tokenizer=tokenizer)
    assert bm25.corpus_size == 3
    assert bm25.avgdl == 5
    assert bm25.doc_len == [4, 6, 5]
