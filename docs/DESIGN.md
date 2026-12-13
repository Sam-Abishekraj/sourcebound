# Design notes

The README has the decisions and the measurements. This file is the formulas and the index lifecycle, so those do not have to live in the README.

## Chunks

Loaders turn a file into sections. Markdown uses `#` to `###`. HTML uses `h1` to `h3`. DOCX uses Heading styles. PDF has no styles, so a line is a heading when it is at most 40 characters, does not end with punctuation, and starts with a capital. Wrapped body lines in the sample PDF are longer than that or start lowercase. "Lost badge" is a heading even though the second word is not capitalised.

A section body under the budget is one chunk. The budget is `chunk_max_chars` minus the heading. The default cap is 800 characters and the overlap is 120, capped at a third of the budget. Longer text splits on blank lines, then sentences, then words. The next chunk starts with the tail of the previous one, cut forward to a space so the overlap is not half a word. The heading is repeated on each piece, as its own short sentence, so a search for the section name still hits a later piece.

Chunk ids are `{doc_id}/{index}-{sha256(text)[:8]}`. The text hash is part of the id, so an edit changes the id and a startup compare can see the drift.

The document hash is SHA-256 of `v1`, the chunk cap, the overlap, and the canonical text (headings and bodies in order). Re-ingesting identical bytes is a no-op. Changing the cap is not.

## BM25

Okapi, over the chunk text, rebuilt from SQLite after every ingest or delete. The corpus is 65 chunks, so rebuilding is cheaper than a second file that can drift.

```
IDF(t) = log(1 + (N - n_t + 0.5) / (n_t + 0.5))
score  = sum_t IDF(t) * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / avgdl))
```

k1 = 1.5, b = 0.75. Each query term counts once. Tokens are lowercase words and numbers. A small stopword list drops "what" and "the" and keeps "not", "no", and digits. There is no stemmer: "password" and "passwords" do not match. A query that shares no terms returns nothing.

## Fusion

```
score(d) = sum over lists  1 / (k + rank(d))
```

k = 60. Rank starts at 1. A duplicate id inside one list is removed before ranking, so it does not open a hole and it does not score twice. Ties break by id.

Dense and BM25 each contribute their top 20. The fused list is cut at 20 before the reranker.

## Rerank and refusal

`Xenova/ms-marco-MiniLM-L-6-v2` scores `(question, passage)` and returns a logit. Higher is a better match. Refuse when there is no hit or the top logit is strictly below `REFUSAL_MIN_SCORE` (default -4). Equal to the threshold is enough to try an answer. The citation check can still refuse after that.

For the ablation, dense-only, BM25-only, and hybrid do not reorder. The same model scores only their top passage, and the same -4 is applied. That is why a retriever that puts a bad passage first can refuse an answerable question even when the gold chunk is at rank 2.

## Citation check

Split the draft on sentence boundaries. For each sentence, read `[n]` markers, then delete them. The evidence is the concatenation of the cited chunk texts.

Unsupported, score 0, when:

- the sentence cites nothing
- an `[n]` is not in the citation list
- any digit-run in the sentence is missing from the evidence (`18` vs `19`)

Otherwise the score is the fraction of content tokens in the sentence that appear in the evidence. Supported when that fraction is at least `CITATION_MIN_OVERLAP` (0.6). Supported sentences are joined back, with their original `[n]` numbers. The response drops citations that no remaining sentence uses.

A verbatim quote scores 1. A paraphrase that swaps most of the words falls under 0.6 and is removed. A sentence that copies the words and flips the claim can still pass if it does not introduce a new number.

## What is stored

SQLite (`data/sourcebound.sqlite`):

- `documents`: doc id, title, source path, format, content hash, updated time
- `chunks`: chunk id, doc id, index, section path, text
- `meta`: the embedding model name last written to Qdrant

Qdrant collection `sourcebound`: one cosine vector, payload copies the chunk fields. Point ids are UUIDv5 of the chunk id.

Write order on update: replace the SQLite rows, delete that doc's points, upsert the new vectors, then drop the in-memory BM25 index so the next search rebuilds it. If the process dies between SQLite and Qdrant, the next startup sees different chunk-id sets, drops the collection, and re-embeds from SQLite. If the configured embedding model name differs from `meta`, it rebuilds even when the ids match, because a new model with the same dimension would otherwise keep stale vectors.

BM25 is never stored. It is always derived from SQLite.
