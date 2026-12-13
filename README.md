# Sourcebound

Sourcebound answers questions about internal HR policy, IT runbooks, and product docs, and it cites the passage the answer came from. The sample corpus is a fictional handbook I wrote for this project (MIT, same as the code). It is not a real company's policy.

People ask a helpdesk questions that are either in a doc or not. The system should quote the passage, or say `not found in the docs`.

## Architecture

```mermaid
flowchart LR
  files[PDF, Markdown, HTML, DOCX] --> chunk[Chunk on headings]
  chunk --> sqlite[SQLite]
  sqlite --> bm25[BM25]
  sqlite --> qdrant[Qdrant dense]
  question[Question] --> bm25
  question --> qdrant
  bm25 --> rrf[Reciprocal rank fusion]
  qdrant --> rrf
  rrf --> rerank[Cross-encoder rerank]
  rerank --> gate{Logit under -4?}
  gate -->|yes| refusal[not found in the docs]
  gate -->|no| draft[Quote or LLM]
  draft --> check[Citation check]
  check --> answer[Answer and passages]
```

## Request flow

`POST /api/ask` does this:

1. Embed the question with `bge-small-en-v1.5` (384 dimensions, ONNX) and search Qdrant. Cosine similarity.
2. Score the same chunks with Okapi BM25.
3. Fuse the two top-20 lists with reciprocal rank fusion, k = 60.
4. Rerank the fused list with `ms-marco-MiniLM-L-6-v2`. The score is a raw logit, not a probability. On a probe, a matching sentence scored about +8 and an unrelated one about -11.
5. If the top logit is below -4, return `not found in the docs` and no citations.
6. Otherwise draft an answer. The default drafter quotes one sentence from the top passage and marks it `[1]`. `LLM_PROVIDER=groq` or `ollama` can write the draft instead. If that call fails, or the key is missing, it falls back to the quote.
7. Each cited sentence is checked against its passage. A sentence with no citation, a bad citation number, a changed number, or too little word overlap is dropped. If nothing remains, the reply is again `not found in the docs`.

`POST /api/search` returns the same ranking with the dense score, the BM25 score, the RRF score, and the rerank logit on each hit. Those four numbers are not on one scale. Fusion uses rank so they do not have to be.

Ingest (`POST /api/ingest`, or `POST /api/ingest/corpus` for the sample handbook) hashes the extracted text plus the chunk settings. The same file is a no-op. A changed file replaces that document's chunks in SQLite and in Qdrant. `DELETE /api/documents/{doc_id}` removes both. SQLite is the source of truth. On startup, if the chunk ids in SQLite and Qdrant differ, Qdrant is rebuilt.

## Design choices

Chunk cap is 800 characters, overlap 120, broken on a word boundary. A handbook section is usually one rule. Keeping it whole means the citation is the rule, not a slice of a sentence. In this corpus that produces 65 chunks, median 201 characters. One section is longer: customer notification in the incident runbook, packed into 4 chunks.

I use RRF instead of adding the dense score to the BM25 score. Those scores are not comparable, and a weighted sum would be a knob I would have to tune. RRF only needs the rank. k = 60 is the usual constant. A duplicate id in one list counts once.

The reranker exists because the first-stage rank is not the same as "this passage answers the question". It is also the refusal signal: one threshold on one logit, shared by every row in the table below. Dense, BM25, and hybrid do not reorder with it. They only get judged on whatever they ranked first. Hybrid plus rerank is the only row that reorders first.

The citation check is lexical on purpose. A third neural net would add RAM and a failure mode that is harder to explain. The check requires every digit-run in the sentence to appear in the passage, and at least 60% of the content words. `[1]` is stripped first, so the marker is not treated as a number. It fails when a true paraphrase uses different words, and it can pass a sentence that copies the words but changes the meaning, as long as the numbers still match. Negation is kept in the token list so "not" is not thrown away, but the check still does not understand scope.

Embeddings and the reranker run through ONNX (`fastembed`), not PyTorch. After `docker compose up` I measured about 452 MiB for the API process and 28 MiB for Qdrant. That is the loaded models plus the 65-chunk index.

There is no auth and one collection. This is a single-handbook demo, not a multi-tenant service.

## Run it

```bash
cp .env.example .env
docker compose up --build
```

Open http://localhost:8000. The API indexes `corpus/` on startup. The first boot downloads the two ONNX models (about 150 MB) into the `model_cache` volume, so it needs to reach Hugging Face once.

The Compose file maps the hostname `qdrant` to the host gateway and talks to the published port. On some Docker bridge setups, container-to-container packets to the Qdrant IP time out even though the published port works. If your bridge is fine, you can delete `extra_hosts` and the service DNS name still points at Qdrant.

Without Compose, point `QDRANT_URL` at a server, or set `QDRANT_PATH` to a local directory, then:

```bash
pip install -e .
uvicorn sourcebound.api:app --port 8000
```

`LLM_PROVIDER` defaults to `extractive`, which needs no key. Set it to `groq` and fill `GROQ_API_KEY`, or to `ollama` with a model you already have. I do not have a Groq key, so every number below is extractive mode.

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

CI on GitHub runs those two commands. It does not download the models.

## Measured results

55 questions in `eval/questions.json`: 45 answerable, 10 not. Gold is a verbatim span in one document. Recall@5 is the fraction of answerable questions with that span in the top 5. MRR uses the same ranking, and a miss is 0. Citation precision is pooled: of the citations on answers we did not refuse, how many chunks contain the gold span. The drafter cites one chunk, the one ranked first. Correct refusal is unanswerable questions that returned `not found in the docs`. I also count answerable questions that were refused, because a system that refuses everything would otherwise look perfect.

The threshold is -4. `python eval/run_eval.py --select-threshold` picks the logit that maximises balanced accuracy on this same set (mean of the keep-rate on answerable questions and the refusal rate on the others), and ties break toward refusing. The exact pick was -4.035. Rounded to -4 it makes the same calls on these 55 questions. That means the refusal numbers are not from a held-out set.

Command, from a checkout with the package installed. It builds a temporary local Qdrant, so Compose does not have to be up. The first run downloads the models.

```bash
python eval/run_eval.py
```

Machine: this VM, an Intel Xeon, Python 3.12.3. Latency is the mean wall clock of `ask` over all 55 questions, after one warmup so model load is not included. The raw file is `eval/results.json`.

| system | recall@5 | MRR | citation precision | correct refusal | answerable refused | mean |
| --- | --- | --- | --- | --- | --- | --- |
| dense | 45/45 | 0.989 | 41/42 | 10/10 | 3/45 | 20.6 ms |
| BM25 | 44/45 | 0.916 | 37/39 | 9/10 | 6/45 | 12.0 ms |
| hybrid | 45/45 | 0.974 | 41/42 | 9/10 | 3/45 | 20.4 ms |
| hybrid + rerank | 45/45 | 0.978 | 42/43 | 9/10 | 2/45 | 172.1 ms |

On this handbook, dense already finds every gold chunk in the top 5, and it has the best MRR. Hybrid matches the recall and is a bit worse on MRR (0.974 vs 0.989). The reranker moves MRR from 0.974 to 0.978, still under dense, and it spends almost all of the extra time. p95 for the full ask was 213.9 ms.

Where the reranker helps on this set is the refusal call and one paraphrase. "How long can the main caregiver stay home on full pay" is rank 2 for dense and rank 1 after rerank. False refusals drop from 3 (dense) to 2. The two it still refuses are "work from home for the whole of May" and "calling the API too often", both paraphrases whose top logit is about -6.

BM25 misses one question in the top 5: "how many wrong passwords" against the doc's "password attempts". There is no stemmer. Its paraphrase recall@5 is 6/7. The other three systems are 7/7 on those seven paraphrases.

The refusal miss, for every system except dense, is "how many stock options does a new hire receive?". The laptop page says IT must confirm stock. The reranker scores that passage +4.2, which is above -4, so the full system answers. Dense happens to rank a passage the judge scores under -4, so it refuses, and it also refuses the retaliation question that the reranker keeps.

Mean stage times for hybrid + rerank, in milliseconds: embed 8.66, dense search 0.71, BM25 0.04, fusion 0.02, rerank 161.97, quote 0.26, citation check 0.05. Indexing the 16 files took 1.1 s.

![Ask page quoting the carry-over rule, with the cited passage open](docs/images/answer.png)

Ask, after "When do carried annual leave days expire?". [1] opens the carry-over passage.

![Refusal with no cited passage](docs/images/refusal.png)

"What is the chief executive's name?" is not in the handbook, so the reply is the refusal string.

![Retrieval score table for the leave question](docs/images/search-scores.png)

The same leave question with dense, BM25, RRF, and rerank scores from `/api/search`.

Screenshots are from the Compose stack on this machine, extractive mode, after the handbook was indexed.

## Limits

The question set is small and the handbook is small, and dense search already saturates recall@5. I would not claim hybrid search wins on this corpus. The interesting part is the refusal threshold and the cases it gets wrong.

The citation check will reject a supported paraphrase that does not reuse the passage's words, and it will accept a sentence that reuses the words but twists them, if the numbers still match.

PDF headings are guessed from short lines. Markdown, HTML, and DOCX use real headings.

No login, no tenants, English only.
