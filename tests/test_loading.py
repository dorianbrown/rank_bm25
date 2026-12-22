import sys
import os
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


def tokenizer(doc):
    return doc.split(" ")


def test_tokenizer():
    bm25 = BM25Okapi(corpus, tokenizer=tokenizer)
    assert bm25.corpus_size == 3
    assert bm25.avgdl == 5
    assert bm25.doc_len == [4, 6, 5]


def test_delta_variants_score_absent_terms_zero():
    # BM25L/BM25Plus delta is a lower bound for documents containing the
    # query term; documents without it must not receive a positive score.
    corpus = [["cat", "sat"], ["dog", "ran", "fast"], ["bird"]]
    for alg in (BM25L(corpus), BM25Plus(corpus)):
        scores = alg.get_scores(["cat"])
        assert scores[0] > 0
        assert scores[1] == 0
        assert scores[2] == 0
        batch = alg.get_batch_scores(["cat"], [1, 2])
        assert batch == [0.0, 0.0]
