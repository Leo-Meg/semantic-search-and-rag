# Semantic search, from the inverted index to RAG

Taking up a first NLP program, a search engine, and giving it the evaluation it lacked.

**Léo Mégret**  
MSc Computational Linguistics, Université Paris Cité

> **Repository status** — step 3 of 3.

---

## Why this repository

In my third undergraduate year, my first real NLP program was a search engine,
with an inverted index, a few preprocessing variants and TF-IDF weighting. In my
final Master's year, my last lab — done in a pair, like all the information
retrieval labs that year — was a complete RAG pipeline, with a vector store and
sentence embeddings.

Three years separate those two pieces of work and the problem is the same:
finding the relevant information in a collection. What changed between them is
the representation.

I rebuild the chain from the beginning, measuring at each step what is gained and
what is lost.

---

## Steps

| | Step | Modules | Tests | Detailed note (French) |
|---|---|---|---:|---|
| **1** | Lexical search: inverted index, TF-IDF, BM25 | `src/corpus.py`, `src/recherche.py` | 24 | [`index-inverse-et-bm25`](notes/index-inverse-et-bm25.md) |
| **2** | Latent semantic analysis, the first search by meaning | `src/semantique.py` | 19 | [`analyse-semantique-latente`](notes/analyse-semantique-latente.md) |
| **3** | The complete RAG pipeline | `src/rag.py` | 20 | [`pipeline-rag`](notes/pipeline-rag.md) |

**63** tests in total.

---

## What each step found

**1. Lexical search: inverted index, TF-IDF, BM25**  
Overall both engines score about 78 % and look equivalent. Split the queries by difficulty and they are not: the average was hiding the only case that mattered.

**2. Latent semantic analysis, the first search by meaning**  
On lexically disjoint queries both engines score 0.333, and SVD rescues none of them. On 21 documents, co-occurrence is too thin for meaning to emerge — a negative result I keep, pinned by a test.

**3. The complete RAG pipeline**  
Chunking multiplies context precision by 5 at constant recall. Re-ranking BM25 results with BM25 changes nothing: a re-ranker only helps if it is of a different nature from the retriever.

---

## Running it

```bash
python -m src.rag

python -m tests.test_recherche
python -m tests.test_semantique
python -m tests.test_rag
```

---

## How I work

**Nothing to download.** The corpus is written into the code. All of my
Master's notebooks began with a `wget` to a university server or a Google Drive
mount. Two years later, half of them no longer run.

**Nothing is claimed without a measurement.** Every figure in this file
corresponds to a command you can re-run.

**Mistakes in my coursework are quoted, not erased.** Where a result I handed in
was wrong or incomplete, I say so and give the correct one.

**Negative results stay.** When an experiment shows the opposite of what I
expected, I write down what I found.

**The code is commented in French**, because that is the language I thought it
out in. The documentation is in English and in French.

---

*Français : [README_FR.md](README_FR.md)*
