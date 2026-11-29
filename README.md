# Rank-BM25: A two line search engine

![Build Status](https://github.com/dorianbrown/rank_bm25/workflows/pytest/badge.svg)
[![PyPI version](https://badge.fury.io/py/rank-bm25.svg)](https://badge.fury.io/py/rank-bm25)
![PyPI - Downloads](https://img.shields.io/pypi/dm/rank_bm25)
[![DOI](https://zenodo.org/badge/166720547.svg)](https://zenodo.org/badge/latestdoi/166720547)
![PyPI - License](https://img.shields.io/pypi/l/rank_bm25)

A collection of algorithms for querying a set of documents and returning the ones most relevant to the query. The most common use case for these algorithms is, as you might have guessed, to create search engines.

So far the algorithms that have been implemented are:
- [x] Okapi BM25
- [x] BM25L
- [x] BM25+
- [ ] BM25-Adpt
- [ ] BM25T 

These algorithms were taken from [this paper](http://www.cs.otago.ac.nz/homepages/andrew/papers/2014-2.pdf), which gives a nice overview of each method, and also benchmarks them against each other. A nice inclusion is that they compare different kinds of preprocessing like stemming vs no-stemming, stopword removal or not, etc. Great read if you're new to the topic. 

> For those looking to use this in large scale production environments, I'd recommend you take a look at something like [retriv](https://github.com/AmenRa/retriv), which is a much more performant python retrieval package. See [#27](https://github.com/dorianbrown/rank_bm25/issues/27)

## Installation
The easiest way to install this package is through `pip`, using
```bash
pip install rank_bm25
```
If you want to be sure you're getting the newest version, you can install it directly from github with
```bash
pip install git+ssh://git@github.com/dorianbrown/rank_bm25.git
```

## Usage
For this example we'll be using the `BM25Okapi` algorithm, but the others are used in pretty much the same way.

### Initalizing

First thing to do is create an instance of the BM25 class, which reads in a corpus of text and does some indexing on it:
```python
from rank_bm25 import BM25Okapi

corpus = [
    "Hello there good man!",
    "It is quite windy in London",
    "How is the weather today?"
]

tokenized_corpus = [doc.split(" ") for doc in corpus]

bm25 = BM25Okapi(tokenized_corpus)
# <rank_bm25.BM25Okapi at 0x1047881d0>
```
Note that this package doesn't do any text preprocessing. If you want to do things like lowercasing, stopword removal, stemming, etc, you need to do it yourself. 

The only requirements is that the class receives a list of lists of strings, which are the document tokens.

### Ranking of documents

Now that we've created our document indexes, we can give it queries and see which documents are the most relevant:
```python
query = "windy London"
tokenized_query = query.split(" ")

doc_scores = bm25.get_scores(tokenized_query)
# array([0.        , 0.93729472, 0.        ])
```
Good to note that we also need to tokenize our query, and apply the same preprocessing steps we did to the documents in order to have an apples-to-apples comparison

Instead of getting the document scores, you can also just retrieve the best documents with
```python
bm25.get_top_n(tokenized_query, corpus, n=1)
# ['It is quite windy in London']
```
And that's pretty much it!

### Saving a tokenized corpus for later use

The classes do not provide a built-in save/load format. For an offline workflow, one option is to save the tokenized corpus and configuration as JSON, then rebuild the index when loading it:

```python
import json
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi

corpus = ["hello there", "windy london", "python testing"]
document_ids = ["doc-1", "doc-2", "doc-3"]
tokens = [text.lower().split() for text in corpus]
parameters = {"k1": 1.5, "b": 0.75, "epsilon": 0.25}
original = BM25Okapi(tokens, **parameters)

snapshot = {
    "document_ids": document_ids,
    "tokens": tokens,
    "parameters": parameters,
    "algorithm": "BM25Okapi",
    "preprocessing": "lowercase-whitespace-v1",
}
path = Path("corpus_snapshot.json")
path.write_text(json.dumps(snapshot), encoding="utf-8")

loaded = json.loads(path.read_text(encoding="utf-8"))
restored = BM25Okapi(loaded["tokens"], **loaded["parameters"])
query = "windy London".lower().split()
np.testing.assert_allclose(original.get_scores(query), restored.get_scores(query))
print(loaded["document_ids"][int(np.argmax(restored.get_scores(query)))])
# doc-2
```

This persists the inputs, not the computed index, so loading still performs indexing work. Keep document IDs in the same order as the tokenized documents. Record the package version, algorithm, parameters and preprocessing configuration with your application, and use the same query preprocessing when loading the snapshot. If original text is needed for display, persist it alongside the IDs as well. Avoid depending on private index attributes as a stable serialization format.
