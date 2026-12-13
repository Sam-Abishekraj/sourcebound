"""Compare dense, BM25, hybrid, and hybrid+rerank on the labelled questions.

The answerer is extractive. There is no paid API in this run. Citation
precision and refusal use that answerer, plus the same cross-encoder logit
threshold as the API. Systems other than hybrid+rerank do not reorder with
the cross-encoder. The threshold is applied to the logit of whatever passage
they ranked first.

    python eval/run_eval.py
    python eval/run_eval.py --select-threshold

--select-threshold prints the logit that maximises balanced accuracy on this
same question set, for hybrid+rerank. It does not write the README. The
reported run uses REFUSAL_MIN_SCORE from the environment or .env.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import tempfile
import time
from pathlib import Path

from sourcebound.config import Settings
from sourcebound.pipeline import MODES, Engine
from sourcebound.types import Hit

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = ROOT / "eval" / "questions.json"
RESULTS_PATH = ROOT / "eval" / "results.json"


def squash(text: str) -> str:
    return " ".join(text.split())


def is_gold(hit: Hit, question: dict) -> bool:
    gold = question["gold"]
    if hit.doc_id != gold["doc_id"]:
        return False
    return squash(gold["contains"]) in squash(hit.text)


def choose_threshold(pairs: list[tuple[float, bool]]) -> tuple[float, float]:
    """Return (threshold, balanced accuracy). Refuse when score < threshold.

    Ties break toward the higher threshold, which refuses more.
    """
    values = sorted({score for score, _ in pairs})
    if not values:
        return 0.0, 0.0
    candidates = [values[0] - 1.0]
    candidates.extend((left + right) / 2 for left, right in zip(values, values[1:], strict=False))
    candidates.append(values[-1] + 1.0)
    best_threshold = candidates[0]
    best_accuracy = -1.0
    for threshold in candidates:
        accuracy = _balanced_accuracy(pairs, threshold)
        if accuracy > best_accuracy or (accuracy == best_accuracy and threshold > best_threshold):
            best_accuracy = accuracy
            best_threshold = threshold
    return best_threshold, best_accuracy


def _balanced_accuracy(pairs: list[tuple[float, bool]], threshold: float) -> float:
    answerable = [score for score, flag in pairs if flag]
    unanswerable = [score for score, flag in pairs if not flag]
    kept = sum(score >= threshold for score in answerable) / len(answerable)
    refused = sum(score < threshold for score in unanswerable) / len(unanswerable)
    return (kept + refused) / 2


def _rate(hits: int, total: int) -> dict:
    return {"hits": hits, "total": total, "rate": round(hits / total, 3) if total else 0.0}


def _mean(values: list[float], digits: int = 1) -> float:
    return round(statistics.fmean(values), digits) if values else 0.0


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return round(ordered[index], 1)


def evaluate(engine: Engine, questions: list[dict]) -> dict:
    per_mode: dict[str, dict] = {
        mode: {
            "recall_hits": 0,
            "mrr": 0.0,
            "citation_good": 0,
            "citation_total": 0,
            "answered": 0,
            "false_refusals": 0,
            "correct_refusals": 0,
            "paraphrase_hits": 0,
            "paraphrase_total": 0,
            "totals_ms": [],
            "rows": [],
        }
        for mode in MODES
    }
    stage_keys = [
        "embed_ms",
        "dense_ms",
        "bm25_ms",
        "fusion_ms",
        "rerank_ms",
        "judge_ms",
        "generate_ms",
        "verify_ms",
    ]
    stages: dict[str, list[float]] = {key: [] for key in stage_keys}
    answerable_total = sum(1 for question in questions if question["answerable"])
    unanswerable_total = len(questions) - answerable_total

    for question in questions:
        for mode in MODES:
            started = time.perf_counter()
            result = engine.ask(question["question"], mode=mode)
            total_ms = (time.perf_counter() - started) * 1000
            hits = result.hits
            bucket = per_mode[mode]
            bucket["totals_ms"].append(total_ms)
            if mode == "hybrid_rerank":
                for key in stage_keys:
                    stages[key].append(result.timings_ms.get(key, 0.0))
            rank = None
            if question["answerable"]:
                for index, hit in enumerate(hits, start=1):
                    if is_gold(hit, question):
                        rank = index
                        break
                if rank is not None and rank <= 5:
                    bucket["recall_hits"] += 1
                bucket["mrr"] += 0.0 if rank is None else 1.0 / rank
                if question["paraphrase"]:
                    bucket["paraphrase_total"] += 1
                    if rank is not None and rank <= 5:
                        bucket["paraphrase_hits"] += 1
                if result.refused:
                    bucket["false_refusals"] += 1
                else:
                    bucket["answered"] += 1
                    for citation in result.citations:
                        bucket["citation_total"] += 1
                        gold_hit = Hit(
                            chunk_id=citation.chunk_id,
                            doc_id=citation.doc_id,
                            title=citation.title,
                            section=citation.section,
                            source=citation.source,
                            text=citation.text,
                        )
                        if is_gold(gold_hit, question):
                            bucket["citation_good"] += 1
            elif result.refused:
                bucket["correct_refusals"] += 1
            bucket["rows"].append(
                {
                    "id": question["id"],
                    "answerable": question["answerable"],
                    "refused": result.refused,
                    "rank": rank,
                    "top_score": None if result.top_score is None else round(result.top_score, 4),
                    "citations": [citation.doc_id for citation in result.citations],
                }
            )

    systems = {}
    for mode, bucket in per_mode.items():
        systems[mode] = {
            "recall_at_5": _rate(bucket["recall_hits"], answerable_total),
            "mrr": round(bucket["mrr"] / answerable_total, 3) if answerable_total else 0.0,
            "citation_precision": _rate(bucket["citation_good"], bucket["citation_total"]),
            "correct_refusal": _rate(bucket["correct_refusals"], unanswerable_total),
            "answerable_refused": _rate(bucket["false_refusals"], answerable_total),
            "paraphrase_recall_at_5": _rate(bucket["paraphrase_hits"], bucket["paraphrase_total"]),
            "mean_latency_ms": _mean(bucket["totals_ms"]),
            "p95_latency_ms": _percentile(bucket["totals_ms"], 0.95),
            "recall_misses": [
                row["id"]
                for row in bucket["rows"]
                if row["answerable"] and (row["rank"] is None or row["rank"] > 5)
            ],
            "refusal_misses": [
                row["id"] for row in bucket["rows"] if not row["answerable"] and not row["refused"]
            ],
            "false_refusal_ids": [
                row["id"] for row in bucket["rows"] if row["answerable"] and row["refused"]
            ],
        }
    return {
        "systems": systems,
        "latency_breakdown_ms": {key: _mean(values, 2) for key, values in stages.items()},
        "questions": {mode: bucket["rows"] for mode, bucket in per_mode.items()},
    }


def corpus_stats(engine: Engine) -> dict:
    chunks = engine.registry.all_chunks()
    lengths = sorted(len(chunk.text) for chunk in chunks)
    sections: dict[tuple[str, str], int] = {}
    for chunk in chunks:
        key = (chunk.doc_id, chunk.section)
        sections[key] = sections.get(key, 0) + 1
    median = lengths[len(lengths) // 2] if lengths else 0
    return {
        "documents": engine.registry.document_count(),
        "chunks": len(chunks),
        "median_chars": median,
        "max_chars": lengths[-1] if lengths else 0,
        "sections_split": sum(1 for count in sections.values() if count > 1),
    }


def machine_info() -> dict:
    cpu = "unknown"
    proc = Path("/proc/cpuinfo")
    if proc.exists():
        for line in proc.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    return {"python": platform.python_version(), "cpu": cpu, "platform": platform.platform()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--select-threshold", action="store_true")
    args = parser.parse_args()
    payload = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    questions = payload["questions"]
    with tempfile.TemporaryDirectory(prefix="sourcebound-eval-") as tmp:
        settings = Settings(
            data_dir=str(Path(tmp) / "data"),
            qdrant_path=str(Path(tmp) / "qdrant"),
            llm_provider="extractive",
            ingest_on_start=False,
            corpus_dir=str(ROOT / "corpus"),
        )
        engine = Engine(settings)
        started = time.perf_counter()
        ingested = engine.ingest_dir(settings.corpus_path())
        ingest_s = time.perf_counter() - started
        stats = corpus_stats(engine)
        engine.ask("warmup question about annual leave")
        if args.select_threshold:
            pairs = []
            for question in questions:
                result = engine.ask(question["question"], mode="hybrid_rerank")
                pairs.append(
                    (
                        result.top_score if result.top_score is not None else -999.0,
                        question["answerable"],
                    )
                )
            threshold, accuracy = choose_threshold(pairs)
            print(f"selected_threshold {threshold:.4f}")
            print(f"balanced_accuracy {accuracy:.4f}")
            answerable_scores = sorted(score for score, flag in pairs if flag)
            other_scores = sorted(score for score, flag in pairs if not flag)
            print(
                "answerable_min",
                answerable_scores[0],
                "answerable_median",
                answerable_scores[len(answerable_scores) // 2],
            )
            print(
                "unanswerable_max",
                other_scores[-1],
                "unanswerable_median",
                other_scores[len(other_scores) // 2],
            )
            engine.close()
            return
        measured = evaluate(engine, questions)
        engine.close()

    report = {
        "machine": machine_info(),
        "llm_provider": "extractive",
        "groq_api_key_set": False,
        "note": (
            "No Groq or Ollama key was available. Numbers are retrieval plus "
            "the extractive answerer and the citation check. The refusal "
            "threshold is the rounded midpoint from --select-threshold on "
            "this same question set."
        ),
        "refusal_min_score": settings.refusal_min_score,
        "citation_min_overlap": settings.citation_min_overlap,
        "candidate_k": settings.candidate_k,
        "answer_k": settings.answer_k,
        "rrf_k": settings.rrf_k,
        "chunk_max_chars": settings.chunk_max_chars,
        "chunk_overlap_chars": settings.chunk_overlap_chars,
        "embedding_model": settings.embedding_model,
        "rerank_model": settings.rerank_model,
        "ingest_seconds": round(ingest_s, 1),
        "corpus": stats,
        "ingested": [
            {"doc_id": item.doc_id, "status": item.status, "chunks": item.chunks}
            for item in ingested
        ],
        **measured,
    }
    RESULTS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _print_table(report)


def _print_table(report: dict) -> None:
    corpus = report["corpus"]
    print(
        "corpus"
        f" documents={corpus['documents']}"
        f" chunks={corpus['chunks']}"
        f" median_chars={corpus['median_chars']}"
        f" split_sections={corpus['sections_split']}"
    )
    print(f"threshold {report['refusal_min_score']}")
    header = (
        f"{'system':<16} {'recall@5':>10} {'MRR':>8} "
        f"{'cite_p':>10} {'refuse':>10} {'false_ref':>10} {'ms':>8}"
    )
    print(header)
    for mode, row in report["systems"].items():
        print(
            f"{mode:<16} "
            f"{row['recall_at_5']['hits']}/{row['recall_at_5']['total']:<7} "
            f"{row['mrr']:<8} "
            f"{row['citation_precision']['hits']}/{row['citation_precision']['total']:<7} "
            f"{row['correct_refusal']['hits']}/{row['correct_refusal']['total']:<7} "
            f"{row['answerable_refused']['hits']}/{row['answerable_refused']['total']:<7} "
            f"{row['mean_latency_ms']}"
        )
    print("breakdown", report["latency_breakdown_ms"])


if __name__ == "__main__":
    main()
